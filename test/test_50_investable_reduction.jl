using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, Clarabel, Logging

# The investable reduction and the weight expansion, issue #678, under the contract #647 fixed.
#
# A Prior Estimator fits on the coverage universe and returns a result on the FULL asset
# universe, where an asset it could not estimate carries `NaN` in `mu` and on the diagonal of
# `sigma`. The optimiser derives the Investable Mask from that result, reduces once at its
# entry, solves over the investable assets alone, and expands the solved weights back into a
# zero vector of the full length.
#
# The oracle is the same optimisation with the non-investable asset removed by hand. The two
# must agree weight for weight, so the tolerances are the solver's own and nothing wider. A
# single Clarabel at tightened tolerances is used for every parity comparison: two identical
# programmes drift apart at the shipped defaults, and the drift is the solver's, not the
# reduction's.

slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
             check_sol = (; allow_local = true, allow_almost = true),
             settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                             "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12,
                             "tol_infeas_abs" => 1e-12, "tol_infeas_rel" => 1e-12))

rng = StableRNG(987654321)
T, N = 200, 5
X = randn(rng, T, N) ./ 100 .+ 0.0005
F = randn(StableRNG(123456789), T, 3) ./ 100
nx = ["a", "b", "c", "d", "e"]
nf = ["f1", "f2", "f3"]
rd = ReturnsResult(; nx = nx, X = X, nf = nf, F = F)
pr = prior(EmpiricalPrior(), rd)

# The non-investable asset, and the universe that survives it.
k = 3
keep = [1, 2, 4, 5]

# The full-universe prior a cross-sectional fit would hand the optimiser.
function nan_prior(pr, k)
    mu = collect(pr.mu)
    sigma = collect(pr.sigma)
    X = collect(pr.X)
    mu[k] = NaN
    sigma[k, :] .= NaN
    sigma[:, k] .= NaN
    X[:, k] .= NaN
    return LowOrderPrior(; X = X, mu = mu, sigma = sigma)
end
prn = nan_prior(pr, k)
prk = LowOrderPrior(; X = pr.X[:, keep], mu = pr.mu[keep], sigma = pr.sigma[keep, keep])
rdk = ReturnsResult(; nx = nx[keep], X = X[:, keep], nf = nf, F = F)

@testset "Investable Mask: derived from the result, never a field on it" begin
    # No prior result carries a mask. The all-investable case is the `nothing` sentinel, not
    # a vector of `true`, and that is what keeps every existing path allocation-free.
    @test isnothing(PortfolioOptimisers.investable_mask(pr))
    @test isnothing(PortfolioOptimisers.investable_mask(prk))
    @test PortfolioOptimisers.investable_mask(prn) == BitVector([1, 1, 0, 1, 1])
    # Either half of the conjunction excludes an asset on its own.
    mu = collect(pr.mu)
    mu[2] = NaN
    @test PortfolioOptimisers.investable_mask(LowOrderPrior(; X = pr.X, mu = mu,
                                                            sigma = pr.sigma)) ==
          BitVector([1, 0, 1, 1, 1])
    sigma = collect(pr.sigma)
    sigma[4, 4] = NaN
    @test PortfolioOptimisers.investable_mask(LowOrderPrior(; X = pr.X, mu = pr.mu,
                                                            sigma = sigma)) ==
          BitVector([1, 1, 1, 0, 1])
    # The diagonal alone decides the mask. An off-diagonal `NaN` between two investable
    # assets is refused, and one that touches an excluded asset is not read.
    sigma = collect(pr.sigma)
    sigma[1, 2] = NaN
    @test_throws PortfolioOptimisers.IsNonFiniteError LowOrderPrior(; X = pr.X, mu = pr.mu,
                                                                    sigma = sigma)
    sigma = collect(pr.sigma)
    sigma[4, 4] = sigma[1, 4] = sigma[4, 1] = NaN
    @test PortfolioOptimisers.investable_mask(LowOrderPrior(; X = pr.X, mu = pr.mu,
                                                            sigma = sigma)) ==
          BitVector([1, 1, 1, 0, 1])
    # An empty investable set has no optimisation to state, so it throws where it is derived
    # rather than passing a zero-asset problem downstream, with an error that names the cause.
    @test_throws PortfolioOptimisers.NoInvestableAssetError PortfolioOptimisers.investable_mask(LowOrderPrior(;
                                                                                                              X = pr.X,
                                                                                                              mu = fill(NaN,
                                                                                                                        N),
                                                                                                              sigma = pr.sigma))
end

@testset "The reduction and the expansion reproduce the hand-reduced problem" begin
    res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = prn, slv = slv)), rd)
    ref = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = prk, slv = slv)), rdk)
    @test isa(res.retcode, PortfolioOptimisers.OptimisationSuccess)
    # The weights come back on the caller's own universe.
    @test length(res.w) == N
    @test length(ref.w) == length(keep)
    # A non-investable asset holds a zero: the optimiser could not trade it.
    @test iszero(res.w[k])
    # And every other weight is the weight the reduced problem solved for.
    @test isapprox(res.w[keep], ref.w; rtol = 1e-8)
    @test isapprox(sum(res.w), 1; rtol = 1e-8)
    # The mask reaches the result through the bundle, so a reader of a walk-forward can tell
    # which assets each fold could trade.
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
    @test isnothing(ref.imsk)
    # The bundle carries the reduced prior, so the model was built over four assets.
    @test size(res.pr.X, 2) == length(keep)
end

@testset "A constraint stated on the full universe binds on the right asset" begin
    sets = UniverseSets(; dict = Dict("nx" => nx))
    # A weight bound written against the full universe, naming an asset that survives.
    wb = WeightBoundsEstimator(; ub = Dict("e" => 0.1))
    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; pe = prn, slv = slv, wb = wb,
                                                sets = sets)), rd)
    @test isa(res.retcode, PortfolioOptimisers.OptimisationSuccess)
    @test res.w[5] <= 0.1 + 1e-8
    @test isapprox(res.w[5], 0.1; atol = 1e-7)
    @test iszero(res.w[k])
    # A linear constraint written against the full universe, naming two surviving assets.
    lcse = LinearConstraintEstimator(; val = "a - b == 0")
    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; pe = prn, slv = slv, lcse = lcse,
                                                sets = sets)), rd)
    @test isa(res.retcode, PortfolioOptimisers.OptimisationSuccess)
    @test isapprox(res.w[1], res.w[2]; atol = 1e-8)
    @test iszero(res.w[k])
end

@testset "Every JuMP head reduces and expands" begin
    # The reduction lives in the shared prelude, and each head takes the same view of itself
    # and of `rd`, so every family that reaches `JuMPOptimisationResult` expands.
    for est in (RiskBudgeting(; opt = JuMPOptimiser(; pe = prn, slv = slv)),
                RelaxedRiskBudgeting(; opt = JuMPOptimiser(; pe = prn, slv = slv)),
                NearOptimalCentring(; opt = JuMPOptimiser(; pe = prn, slv = slv)))
        res = optimise(est, rd)
        @test isa(res.retcode, PortfolioOptimisers.OptimisationSuccess)
        @test length(res.w) == N
        @test iszero(res.w[k])
        @test isapprox(sum(res.w), 1; rtol = 1e-8)
        @test res.imsk == BitVector([1, 1, 0, 1, 1])
    end
    fsets = UniverseSets(; dict = Dict("nx" => nf))
    res = optimise(FactorRiskContribution(; opt = JuMPOptimiser(; pe = prn, slv = slv),
                                          sets = fsets), rd)
    @test length(res.w) == N
    @test iszero(res.w[k])
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
end

@testset "The efficient frontier expands every sweep point" begin
    lb = Frontier(; N = 3)
    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; pe = prn, slv = slv,
                                                ret = ArithmeticReturn(;
                                                                       settings = JuMPReturnsSettings(;
                                                                                                      lb = lb)))),
                   rd)
    @test length(res.w) == 3
    @test all(w -> length(w) == N, res.w)
    @test all(w -> iszero(w[k]), res.w)
end

@testset "The expansion on its own terms" begin
    sol = PortfolioOptimisers.JuMPOptimisationSolution(; w = [0.25, 0.25, 0.5])
    imsk = BitVector([1, 1, 0, 1, 0])
    # The `nothing` sentinel returns the very object it was given: the all-investable path
    # copies nothing.
    @test PortfolioOptimisers.expand_investable_weights(nothing, sol) === sol
    out = PortfolioOptimisers.expand_investable_weights(imsk, sol)
    @test out.w == [0.25, 0.25, 0.0, 0.5, 0.0]
    # A failed solve carries `NaN` at each solved position. The expansion keeps the
    # distinction between an asset the optimiser tried and one it never could.
    nan_sol = PortfolioOptimisers.JuMPOptimisationSolution(; w = fill(NaN, 3))
    out = PortfolioOptimisers.expand_investable_weights(imsk, nan_sol)
    @test iszero(out.w[3])
    @test iszero(out.w[5])
    @test all(isnan, out.w[[1, 2, 4]])
    # The vector route, one solution per frontier point.
    outs = PortfolioOptimisers.expand_investable_weights(imsk, [sol, sol])
    @test length(outs) == 2
    @test all(o -> o.w == [0.25, 0.25, 0.0, 0.5, 0.0], outs)
    # A mask and a solution from different optimisations are refused where they meet.
    @test_throws DimensionMismatch PortfolioOptimisers.expand_investable_weights(BitVector([1,
                                                                                            1,
                                                                                            1,
                                                                                            1,
                                                                                            0]),
                                                                                 sol)
end

@testset "The all-investable path is the path it was" begin
    # Nothing about an ordinary optimisation changes: no mask, no reduction, no expansion.
    res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pr, slv = slv)), rd)
    @test isnothing(res.imsk)
    @test length(res.w) == N
    @test size(res.pr.X, 2) == N
    @test isapprox(sum(res.w), 1; rtol = 1e-8)
    # And the bundle keeps its own default, so a caller building one by hand states nothing.
    attrs = PortfolioOptimisers.resolve_jump_optimiser(JuMPOptimiser(; pe = pr, slv = slv),
                                                       rd)
    @test isnothing(attrs.imsk)
end

@testset "The reduction reaches the optimiser view and the bundle" begin
    # `investable_reduction` is the seam: it derives the mask and takes the three views. The
    # `nothing` method returns its arguments untouched, which is what dispatch buys.
    opt = JuMPOptimiser(; pe = pr, slv = slv)
    imsk, pro, opto, rdo = PortfolioOptimisers.investable_reduction(pr, opt, rd)
    @test isnothing(imsk)
    @test pro === pr
    @test opto === opt
    @test rdo === rd
    imsk, pro, opto, rdo = PortfolioOptimisers.investable_reduction(prn, opt, rd)
    @test imsk == BitVector([1, 1, 0, 1, 1])
    @test size(pro.X, 2) == length(keep)
    @test size(rdo.X, 2) == length(keep)
    @test rdo.nx == nx[keep]
    # The factor axis is untouched: the mask indexes assets.
    @test rdo.nf == nf
    @test size(rdo.F, 2) == length(nf)
    # And the head-side view, which reduces what the bundle does not carry.
    mr = MeanRisk(; w_ini = collect(1:N) ./ sum(1:N), opt = opt)
    mro, rdo = PortfolioOptimisers.investable_view(mr, rd, prn, imsk, Int[])
    @test length(mro.w_ini) == length(keep)
    @test mro.w_ini == (collect(1:N) ./ sum(1:N))[keep]
    @test size(rdo.X, 2) == length(keep)
    # The `nothing` method leaves both alone.
    mro, rdo = PortfolioOptimisers.investable_view(mr, rd, pr, nothing, Int[])
    @test mro === mr
    @test rdo === rd
end

@testset "After the first optimise, the universe walk of the head infers no more (#2761)" begin
    # The walk of a head was inferred inside `optimise`, and that inference was limited and
    # not cached, so each later call that reached the walk by dynamic dispatch inferred it
    # again. The order of inference decides it, so the check runs in a fresh process, where
    # `optimise` infers the walk first. The head holds the solver of the README example.
    script = raw"""
    using LinearAlgebra
    BLAS.set_num_threads(1)
    using PortfolioOptimisers, StableRNGs, Clarabel
    function compile_ms(f)
        Base.cumulative_compile_timing(true)
        t0 = Base.cumulative_compile_time_ns()[1]
        f()
        t1 = Base.cumulative_compile_time_ns()[1]
        Base.cumulative_compile_timing(false)
        return (t1 - t0) / 1e6
    end
    rd = ReturnsResult(; nx = ["A$i" for i in 1:6], X = randn(StableRNG(1), 60, 6) ./ 100)
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false, "max_step_fraction" => 0.9),
                 check_sol = (; allow_local = true, allow_almost = true))
    mr = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
    optimise(mr, rd)
    ms = [compile_ms(() -> PortfolioOptimisers.assert_universe_axis_order(mr, rd))
          for _ in 1:3]
    println("WALK_COMPILE_MS ", join(ms, " "))
    """
    cmd = `$(Base.julia_cmd()) --startup-file=no -t 1 --project=$(Base.active_project()) -e $script`
    out = Pipe()
    p = run(pipeline(cmd; stdout = out); wait = false)
    # A process that has exited has no PID to read, so read it before the wait.
    pid = getpid(p)
    close(out.in)
    lines = readlines(out)
    wait(p)
    # Under coverage, the fresh process inherits the flag and writes counter files of its own
    # beside the source. Delete those of this process alone, so that none stays.
    if Base.JLOptions().code_coverage != 0
        for dir in (pkgdir(PortfolioOptimisers, "src"), pkgdir(PortfolioOptimisers, "ext"))
            for (root, _, files) in walkdir(dir), f in files
                if endswith(f, ".$pid.cov")
                    rm(joinpath(root, f); force = true)
                end
            end
        end
    end
    @test success(p)
    line = only(filter(startswith("WALK_COMPILE_MS "), lines))
    ms = parse.(Float64, split(line)[2:end])
    # The first call from the global scope can compile its entry once. The old walk inferred
    # again on each later call, about 0.25 ms each.
    @test ms[2] == 0
    @test ms[3] == 0
end

# The naive and meta families, issue #676, under ADR 0115. `InverseVolatility`, `Stacking`
# and `SubsetResampling` each reduce once at their entry through the same shared verb the
# JuMP prelude uses, and each result expands in its keyword constructor. A meta family
# composes two masks: its own at its entry, and each inner head's inside its own solve.

@testset "The plain-vector expansion on its own terms" begin
    imsk = BitVector([1, 1, 0, 1, 1])
    w = [0.1, 0.2, 0.3, 0.4]
    # The `nothing` sentinel returns the very object it was given, as the JuMP route does.
    @test PortfolioOptimisers.expand_investable_weights(nothing, w) === w
    # A naive head whose finaliser gave up records no weights, and no mask makes them.
    @test isnothing(PortfolioOptimisers.expand_investable_weights(nothing, nothing))
    @test isnothing(PortfolioOptimisers.expand_investable_weights(imsk, nothing))
    @test PortfolioOptimisers.expand_investable_weights(imsk, w) ==
          [0.1, 0.2, 0.0, 0.3, 0.4]
    # A failed solve carries `NaN` at each solved position, and the expansion keeps the
    # distinction between an asset the optimiser tried and one it never could.
    out = PortfolioOptimisers.expand_investable_weights(imsk, fill(NaN, 4))
    @test iszero(out[k])
    @test all(isnan, out[keep])
    # The frontier route, one weight vector per sweep point.
    @test PortfolioOptimisers.expand_investable_weights(imsk, [w, reverse(w)]) ==
          [[0.1, 0.2, 0.0, 0.3, 0.4], [0.4, 0.3, 0.0, 0.2, 0.1]]
    # A mask and a weight vector from different optimisations are refused where they meet.
    @test_throws DimensionMismatch PortfolioOptimisers.expand_investable_weights(imsk,
                                                                                 [0.5, 0.5])
end

@testset "InverseVolatility reduces and expands" begin
    res = optimise(InverseVolatility(; pe = prn), rd)
    oracle = optimise(InverseVolatility(; pe = prk), rdk)
    # The oracle is the same optimisation with the non-investable asset removed by hand.
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
    @test isnothing(oracle.imsk)
    @test length(res.w) == N
    @test iszero(res.w[k])
    @test isapprox(res.w[keep], oracle.w)
    # The result carries the objects of the reduced universe beside the mask.
    @test size(res.pr.X, 2) == length(keep)
    # The all-investable path is the path it was.
    plain = optimise(InverseVolatility(; pe = pr), rd)
    @test isnothing(plain.imsk)
    @test length(plain.w) == N
    # No investable asset is refused where the mask is derived. The solve states no
    # universe, so it fails and its fallback runs (#2559).
    prz = LowOrderPrior(; X = pr.X, mu = fill(NaN, N), sigma = pr.sigma)
    @test_throws PortfolioOptimisers.NoInvestableAssetError PortfolioOptimisers.investable_mask(prz)
    resz = optimise(InverseVolatility(; pe = prz), rd)
    @test isa(resz.retcode, OptimisationFailure)
    @test all(isnan, resz.w)
end

# The two prior-free naive heads, issue #859, under ADR 0120. `EqualWeighted` and
# `RandomWeighted` fit no prior, so no Prior Result yields an Investable Mask for them. Each
# derives the Coverage Universe of its own window instead, through the verb of ADR 0117,
# weights the assets it keeps, and carries that universe as `imsk`. Every optimisation
# result of the library therefore carries a mask, and a reader has one idiom.
#
# The oracle is the one every other family here uses: the same head on the panel with the
# dead column removed by hand, weight for weight.

# A listing inside the window: asset `k` has no quote over the first thirty observations.
Xg = copy(X)
Xg[1:30, k] .= NaN
rdg = ReturnsResult(; nx = nx, X = Xg, nf = nf, F = F)

# The same asset, live and quoted, but outside the universe over an inactive spell. Its
# price is finite at every row, so only the panel's active mask says it must not be traded.
stale_amsk = trues(T, N)
stale_amsk[10:20, k] .= false
function naive_panel(amsk)
    return AssetPanel(; pf = [NumericPanelField(; name = "mcap", vals = ones(T, N))],
                      amsk = amsk, emsk = amsk)
end
rds = ReturnsResult(; nx = nx, X = X, nf = nf, F = F, pnl = naive_panel(stale_amsk))

@testset "EqualWeighted reduces to the Coverage Universe and expands" begin
    res = optimise(EqualWeighted(), rdg)
    oracle = optimise(EqualWeighted(), rdk)
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
    @test isnothing(oracle.imsk)
    # The weights come back on the caller's own universe, and the dead asset holds a zero.
    @test length(res.w) == N
    @test iszero(res.w[k])
    @test isapprox(res.w[keep], oracle.w)
    @test isapprox(sum(res.w), 1)
    # The result carries the objects of the reduced universe beside the mask.
    @test size(res.pr.X, 2) == length(keep)
    # A stale finite price during an inactive spell weights nothing: the active mask of the
    # Asset Panel excludes the asset on its own, with every return finite.
    @test all(isfinite, X)
    res = optimise(EqualWeighted(), rds)
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
    @test iszero(res.w[k])
    @test isapprox(res.w[keep], oracle.w)
    # A complete window is the path it was: no mask, no reduction, no expansion.
    plain = optimise(EqualWeighted(), rd)
    @test isnothing(plain.imsk)
    @test length(plain.w) == N
    @test isapprox(plain.w, fill(inv(N), N))
    # A weight bound stated over the full universe binds on the right asset, because the
    # sets and the bounds are viewed by the same index the returns are.
    sets = UniverseSets(; dict = Dict("nx" => nx))
    wb = WeightBoundsEstimator(; ub = Dict("e" => 0.1))
    res = optimise(EqualWeighted(; wb = wb, sets = sets), rdg)
    @test iszero(res.w[k])
    @test isapprox(res.w[5], 0.1)
    @test isapprox(sum(res.w), 1)
    # An all-dead window has no universe to weight. The solve fails with the reason of the
    # refusal that the mask is derived with, and the derivation still refuses.
    Xdead = copy(X)
    Xdead[1, :] .= NaN
    for rdead in (ReturnsResult(; nx = nx, X = Xdead),
                  ReturnsResult(; nx = nx, X = X, pnl = naive_panel(falses(T, N))))
        resd = optimise(EqualWeighted(), rdead)
        @test isa(resd.retcode, OptimisationFailure)
        @test occursin("Coverage Universe", resd.retcode.res)
        @test all(isnan, resd.w)
        @test_throws PortfolioOptimisers.IsEmptyError PortfolioOptimisers.coverage_reduction(EqualWeighted(),
                                                                                             rdead)
    end
end

@testset "RandomWeighted draws over the Coverage Universe" begin
    res = optimise(RandomWeighted(; seed = 42), rdg)
    oracle = optimise(RandomWeighted(; seed = 42), rdk)
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
    @test isnothing(oracle.imsk)
    @test length(res.w) == N
    @test iszero(res.w[k])
    @test isapprox(res.w[keep], oracle.w)
    @test isapprox(sum(res.w), 1)
    # A vector `alpha` is one concentration per asset of the full universe, so the draw over
    # the reduced universe is the draw the hand-reduced concentrations give.
    alpha = collect(1.0:N)
    res = optimise(RandomWeighted(; alpha = alpha, seed = 42), rdg)
    oracle = optimise(RandomWeighted(; alpha = alpha[keep], seed = 42), rdk)
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
    @test iszero(res.w[k])
    @test isapprox(res.w[keep], oracle.w)
    # And its length is checked against the full width, because that is the universe the
    # caller states it over.
    @test_throws DimensionMismatch optimise(RandomWeighted(; alpha = alpha[keep],
                                                           seed = 42), rdg)
    # The inactive spell excludes the asset here too.
    res = optimise(RandomWeighted(; seed = 42), rds)
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
    @test iszero(res.w[k])
    # A complete window is the path it was.
    plain = optimise(RandomWeighted(; seed = 42), rd)
    @test isnothing(plain.imsk)
    @test length(plain.w) == N
end

@testset "A walk-forward over a changing universe weights each fold's live assets" begin
    # One panel with a listing and a delisting, stated in the returns and in the active mask
    # alike, as a real panel states them.
    Xw = copy(X)
    wamsk = trues(T, N)
    Xw[1:40, 5] .= NaN            # asset 5 lists at observation 41
    wamsk[1:40, 5] .= false
    Xw[151:end, 3] .= NaN         # asset 3 delists after observation 150
    wamsk[151:end, 3] .= false
    rdw = ReturnsResult(; nx = nx, X = Xw,
                        pnl = AssetPanel(;
                                         pf = [NumericPanelField(; name = "mcap",
                                                                 vals = ones(T, N))],
                                         amsk = wamsk, emsk = wamsk))
    cv = IndexWalkForward(60, 20)
    (; train_idx) = split(cv, rdw)
    mpr = PortfolioOptimisers.fit_and_predict(EqualWeighted(), rdw, cv)
    @test length(mpr.pred) == length(train_idx)
    for (pred, tr) in zip(mpr.pred, train_idx)
        # The fold's mask is the Coverage Universe of its own training window, written out
        # by hand: finite at every row of the window, and active at every row of it.
        hand = BitVector([all(isfinite, view(Xw, tr, j)) && all(view(wamsk, tr, j))
                          for j in 1:N])
        expected = all(hand) ? nothing : hand
        @test pred.res.imsk == expected
        # The weights come back on the caller's universe, and an asset the fold could not
        # trade holds a zero.
        @test length(pred.res.w) == N
        @test isapprox(sum(pred.res.w), 1)
        @test all(iszero, view(pred.res.w, .!hand))
        @test all(isapprox(inv(count(hand))), view(pred.res.w, hand))
    end
    # The two ends of the run disagree about the universe, which is the point of the test.
    @test mpr.pred[1].res.imsk == BitVector([1, 1, 1, 1, 0])
    @test isnothing(mpr.pred[3].res.imsk)
    @test mpr.pred[end].res.imsk == BitVector([1, 1, 0, 1, 1])
end

@testset "SubsetResampling draws its subsets from the investable universe" begin
    sr(pe) = SubsetResampling(; pe = pe, opt = InverseVolatility(), subset_size = 3,
                              n_subsets = 3, seed = 42)
    res = optimise(sr(prn), rd)
    oracle = optimise(sr(prk), rdk)
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
    @test length(res.w) == N
    @test iszero(res.w[k])
    @test isapprox(res.w[keep], oracle.w)
    # The subset index is in reduced positions, as `pr`, `wb` and `fees` are, so no subset
    # can name a dead asset and the draw needs no second filter.
    @test size(res.idx) == (3, 3)
    @test all(res.idx .<= length(keep))
    @test res.idx == oracle.idx
    # A subset larger than the investable universe refuses where the count is checked,
    # rather than drawing a dead asset to make up the number.
    @test_throws ArgumentError optimise(SubsetResampling(; pe = prn,
                                                         opt = InverseVolatility(),
                                                         subset_size = 3, n_subsets = 5,
                                                         seed = 42), rd)
    # A rebuild never expands a second time: it goes through the positional constructor.
    @test PortfolioOptimisers.factory(res, nothing).w == res.w
    @test PortfolioOptimisers.set_retcode(res, OptimisationFailure()).w == res.w
end

@testset "Stacking reduces once, and its candidates compose their own masks" begin
    st(pe) = Stacking(; pe = pe, opti = [InverseVolatility(), EqualWeighted()],
                      opto = InverseVolatility())
    res = optimise(st(prn), rd)
    oracle = optimise(st(prk), rdk)
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
    @test length(res.w) == N
    @test iszero(res.w[k])
    @test isapprox(res.w[keep], oracle.w)
    # Every candidate solved the reduced universe, so its own record is the reduced width.
    @test all(r -> length(r.w) == length(keep), res.resi)
    @test PortfolioOptimisers.set_retcode(res, OptimisationFailure()).w == res.w
    # A JuMP candidate reduces again inside its own solve, and the two masks compose to the
    # same answer as the hand-reduced problem.
    stj(pe) = Stacking(; pe = pe,
                       opti = [MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv)),
                               EqualWeighted()], opto = InverseVolatility())
    res = optimise(stj(prn), rd)
    oracle = optimise(stj(prk), rdk)
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
    @test iszero(res.w[k])
    @test isapprox(res.w[keep], oracle.w; rtol = 5e-6)
end

# The hierarchical, and the nested clustered, families, issue #675, under ADR 0115. The rule
# is the JuMP one, carried outward: reduce once at the entry, immediately after the prior fit
# and before the clustering, then expand in the keyword constructor of the result. The oracle
# is again the same optimisation with the non-investable asset removed by hand.

# Every hierarchical head takes the same pair of configurations: the full universe with a
# `NaN` asset, and the universe that survives it.
optn = HierarchicalOptimiser(; pe = prn)
optk = HierarchicalOptimiser(; pe = prk)

function test_hierarchical_parity(res, ref)
    @test isa(res.retcode, PortfolioOptimisers.OptimisationSuccess)
    @test isa(ref.retcode, PortfolioOptimisers.OptimisationSuccess)
    # The weights come back on the caller's own universe.
    @test length(res.w) == N
    @test length(ref.w) == length(keep)
    # A non-investable asset holds a zero: the optimiser could not trade it.
    @test iszero(res.w[k])
    # And every other weight is the weight the hand-reduced problem solved for.
    @test isapprox(res.w[keep], ref.w; rtol = 1e-10)
    @test isapprox(sum(res.w), 1; rtol = 1e-10)
    # The mask reaches the result, so a reader of a walk-forward can tell which assets each
    # fold could trade, with the same idiom the JuMP results answer.
    @test res.imsk == BitVector([1, 1, 0, 1, 1])
    @test isnothing(ref.imsk)
    # The result carries the objects of the reduced universe beside the mask.
    @test size(res.pr.X, 2) == length(keep)
    @test length(res.wb.lb) == length(keep)
    return nothing
end

@testset "Hierarchical Risk Parity reduces and expands" begin
    # One measure.
    test_hierarchical_parity(optimise(HierarchicalRiskParity(; opt = optn), rd),
                             optimise(HierarchicalRiskParity(; opt = optk), rdk))
    # And a vector of them, which takes the scalarised branch.
    rs = [Variance(), ConditionalValueatRisk()]
    test_hierarchical_parity(optimise(HierarchicalRiskParity(; r = rs, opt = optn), rd),
                             optimise(HierarchicalRiskParity(; r = rs, opt = optk), rdk))
    # The clustering is built from the reduced prior, so it holds one leaf per live asset.
    res = optimise(HierarchicalRiskParity(; opt = optn), rd)
    @test length(assignments(res.ser.clr)) == length(keep)
end

@testset "Hierarchical Equal Risk Contribution reduces and expands" begin
    test_hierarchical_parity(optimise(HierarchicalEqualRiskContribution(; opt = optn), rd),
                             optimise(HierarchicalEqualRiskContribution(; opt = optk), rdk))
    test_hierarchical_parity(optimise(HierarchicalEqualRiskContribution(; ri = [Variance()],
                                                                        ro = Variance(),
                                                                        opt = optn), rd),
                             optimise(HierarchicalEqualRiskContribution(; ri = [Variance()],
                                                                        ro = Variance(),
                                                                        opt = optk), rdk))
end

@testset "Schur Complement HRP reduces and expands" begin
    # One parameter bundle.
    test_hierarchical_parity(optimise(SchurComplementHierarchicalRiskParity(; opt = optn),
                                      rd),
                             optimise(SchurComplementHierarchicalRiskParity(; opt = optk),
                                      rdk))
    # And a vector of them, which blends over portfolios.
    ps = [SchurComplementParameters(; gamma = 0.5),
          SchurComplementParameters(; gamma = 0.25)]
    test_hierarchical_parity(optimise(SchurComplementHierarchicalRiskParity(; params = ps,
                                                                            opt = optn),
                                      rd),
                             optimise(SchurComplementHierarchicalRiskParity(; params = ps,
                                                                            opt = optk),
                                      rdk))
end

@testset "Schur Complement HRP carries its fee, as Hierarchical Risk Parity does (#1296)" begin
    fees = Fees(; l = fill(0.001, N), s = fill(0.002, N))
    feesk = Fees(; l = fill(0.001, length(keep)), s = fill(0.002, length(keep)))
    hopt = HierarchicalOptimiser(; pe = prn, fees = fees)
    hrp = optimise(HierarchicalRiskParity(; opt = hopt), rd)
    ps = [SchurComplementParameters(; gamma = 0.5),
          SchurComplementParameters(; gamma = 0.25)]
    for sh in (SchurComplementHierarchicalRiskParity(; opt = hopt),
               SchurComplementHierarchicalRiskParity(; params = ps, opt = hopt))
        res = optimise(sh, rd)
        # The fee sits on the reduced universe, marked with the mask, as the HRP fee does.
        @test res.fees.imsk == res.imsk == hrp.fees.imsk
        @test collect(res.fees.l) == collect(hrp.fees.l) == feesk.l
        @test collect(res.fees.s) == feesk.s
        # The net returns are net of the fee.
        @test calc_net_returns(res, X) ≈ calc_net_returns(res.w[keep], X[:, keep], feesk)
        # The allocation reads no fee: a variance is not moved by it.
        ref = optimise(SchurComplementHierarchicalRiskParity(; params = sh.params,
                                                             opt = HierarchicalOptimiser(;
                                                                                         pe = prn)),
                       rd)
        @test res.w == ref.w
        @test isnothing(ref.fees)
    end
    # A forced exit rides on the result, where the fold charges it, as it does for HRP.
    lqf = Fees(; l = fill(0.001, N), lq = Turnover(; w = fill(0.2, N), val = 0.01))
    lopt = HierarchicalOptimiser(; pe = prn, fees = lqf)
    res = optimise(SchurComplementHierarchicalRiskParity(; opt = lopt), rd)
    ref = optimise(HierarchicalRiskParity(; opt = lopt), rd)
    @test !isnothing(res.fees.lq)
    @test collect(res.fees.lq.w) == collect(ref.fees.lq.w)
    # The all-investable path carries the fee too, and the net returns net it.
    res = optimise(SchurComplementHierarchicalRiskParity(;
                                                         opt = HierarchicalOptimiser(;
                                                                                     pe = pr,
                                                                                     fees = fees)),
                   rd)
    @test isnothing(res.imsk)
    @test res.fees.l == fees.l
    @test !(calc_net_returns(res, X) ≈ X * res.w)
    @test calc_net_returns(res, X) ≈ calc_net_returns(res.w, X, fees)
end

@testset "Nested Clustered reduces once, and the cluster slice indexes the reduced axis" begin
    # The reduction happens before the clustering, so no cluster holds a non-investable
    # asset and every `port_opt_view(opti, cl, X)` below indexes the reduced universe.
    res = optimise(NestedClustered(; pe = prn, opti = HierarchicalRiskParity(),
                                   opto = HierarchicalRiskParity()), rd)
    ref = optimise(NestedClustered(; pe = prk, opti = HierarchicalRiskParity(),
                                   opto = HierarchicalRiskParity()), rdk)
    test_hierarchical_parity(res, ref)
    # Every inner result is a result of its own cluster of live assets, so the widths sum to
    # the reduced universe rather than to the full one.
    @test sum(length(r.w) for r in res.resi) == length(keep)
end

@testset "A pre-fitted clustering of the wrong width is refused" begin
    # `clusterise` returns a fitted result unchanged and nothing slices its leaf order, so a
    # clustering of the full universe against a reduced one would index the wrong columns.
    clr = optimise(HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = pr)), rd).ser.clr
    @test length(assignments(clr)) == N
    # The same clustering is correct when nothing is reduced.
    res = optimise(HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = pr),
                                          ser = HierarchicalSeriation(; cle = clr)), rd)
    @test isa(res.retcode, PortfolioOptimisers.OptimisationSuccess)
    # And refused when the mask has narrowed the universe under it.
    for opt in (HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = prn),
                                       ser = HierarchicalSeriation(; cle = clr)),
                HierarchicalEqualRiskContribution(; opt = HierarchicalOptimiser(; pe = prn),
                                                  cle = clr),
                SchurComplementHierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = prn),
                                                      ser = HierarchicalSeriation(; cle = clr)),
                NestedClustered(; pe = prn, cle = clr, opti = HierarchicalRiskParity(),
                                opto = HierarchicalRiskParity()))
        @test_throws DimensionMismatch optimise(opt, rd)
    end
end

@testset "The hierarchical all-investable path is the path it was" begin
    # No mask, no reduction, no expansion, and every result of the family says so the same
    # way.
    for opt in (HierarchicalRiskParity(; opt = optk),
                HierarchicalEqualRiskContribution(; opt = optk),
                SchurComplementHierarchicalRiskParity(; opt = optk),
                NestedClustered(; pe = prk, opti = HierarchicalRiskParity(),
                                opto = HierarchicalRiskParity()))
        res = optimise(opt, rdk)
        @test isnothing(res.imsk)
        @test length(res.w) == length(keep)
        @test isapprox(sum(res.w), 1; rtol = 1e-10)
    end
end

@testset "The reduction verb takes a hierarchical head" begin
    # One verb, bound to the root, so the head itself is what reduces outside the JuMP
    # families: its own `port_opt_view` slices every estimator it holds.
    hrp = HierarchicalRiskParity(; opt = optn)
    imsk, pro, hrpo, rdo = PortfolioOptimisers.investable_reduction(prn, hrp, rd)
    @test imsk == BitVector([1, 1, 0, 1, 1])
    @test size(pro.X, 2) == length(keep)
    @test size(rdo.X, 2) == length(keep)
    @test size(hrpo.opt.pe.X, 2) == length(keep)
    @test isa(hrpo, HierarchicalRiskParity)
    # And the `nothing` method returns the head untouched.
    hrp = HierarchicalRiskParity(; opt = optk)
    imsk, pro, hrpo, rdo = PortfolioOptimisers.investable_reduction(prk, hrp, rdk)
    @test isnothing(imsk)
    @test pro === prk
    @test hrpo === hrp
    @test rdo === rdk
end

# The Non-Investable Axis, issue #911 and ADR 0124.
#
# Every name-keyed estimator but the fee is resolved AFTER the door, against a `sets` the
# view has already narrowed. A name the caller stated over the universe they were given is
# gone from it by then, so the term was dropped under `strict = false` and refused with an
# `ArgumentError` under `strict = true` — on a name that was correct when it was written,
# for a departure the caller could not foresee.
#
# The door now declares the departed names on the sets under `nikey`, after it takes the
# view. Resolution finds them there and skips them in silence; a name on neither axis is
# still refused, because that is what `strict` is for.

@testset "The Non-Investable Axis is minted, validated, and dropped by a view" begin
    # Bare and unique: a departure happens once, and an asset is investable or it is not.
    @test_throws ArgumentError UniverseSets(;
                                            dict = Dict("nx" => ["a", "b"],
                                                        "ni" => ["c", "c"]))
    @test_throws ArgumentError UniverseSets(;
                                            dict = Dict("nx" => ["a", "b", "c"],
                                                        "ni" => ["c"]))
    # The message counts the names on both axes.
    @test_throws "2 name(s) are on both" UniverseSets(;
                                                      dict = Dict("nx" => ["a", "b", "c"],
                                                                  "ni" => ["b", "c", "d"]))
    # The seventh prefix joins the mutual-exclusion grammar.
    @test_throws ArgumentError UniverseSets(; xkey = "ni", nikey = "n",
                                            dict = Dict("ni" => ["a", "b"]))

    sred = UniverseSets(; dict = Dict("nx" => nx[keep]))
    # Minting declares the axis; an empty complement declares nothing, because nothing left.
    smint = PortfolioOptimisers.non_investable_sets(sred, [nx[k]])
    @test smint.dict["ni"] == [nx[k]]
    @test smint.nikey == "ni"
    @test PortfolioOptimisers.non_investable_sets(sred, String[]) === sred
    @test isnothing(PortfolioOptimisers.non_investable_sets(nothing, [nx[k]]))
    # The mask is the truth inside a door: a hand-authored axis is overwritten, not merged.
    shand = UniverseSets(; dict = Dict("nx" => nx[keep], "ni" => ["zz"]))
    @test PortfolioOptimisers.non_investable_sets(shand, [nx[k]]).dict["ni"] == [nx[k]]

    # A view drops the axis, matched EXACTLY: only a door mints one, and a plain group whose
    # name merely starts with the key is not swept away with it.
    slook = UniverseSets(;
                         dict = Dict("nx" => nx[keep], "ni" => [nx[k]],
                                     "nikkei225" => ["a", "b"]))
    sview = PortfolioOptimisers.port_opt_view(slook, [1, 2])
    @test !haskey(sview.dict, "ni")
    @test sview.dict["nikkei225"] == ["a", "b"]
    @test sview.dict["nx"] == ["a", "b"]
    @test sview.nikey == "ni"
end

@testset "A door declares the axis, and announces the departure once" begin
    sets = UniverseSets(; dict = Dict("nx" => nx))
    # The prior-fitting door.
    opt = JuMPOptimiser(; pe = prn, sets = sets, slv = slv)
    _, _, opto, _ = @test_logs (:info,) PortfolioOptimisers.investable_reduction(prn, opt,
                                                                                 rd)
    @test opto.sets.dict["ni"] == [nx[k]]
    @test opto.sets.dict["nx"] == nx[keep]
    # A head that reaches its sets through a nested optimiser is served by a forwarder.
    hrp = HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = prn, sets = sets))
    _, _, hrpo, _ = PortfolioOptimisers.investable_reduction(prn, hrp, rd)
    @test hrpo.opt.sets.dict["ni"] == [nx[k]]
    # The all-investable path declares nothing and says nothing.
    optf = JuMPOptimiser(; pe = prk, sets = UniverseSets(; dict = Dict("nx" => nx[keep])),
                         slv = slv)
    _, _, optfo, _ = PortfolioOptimisers.investable_reduction(prk, optf, rdk)
    @test !haskey(optfo.sets.dict, "ni")
    # The prior-free door is a door too: a Coverage Universe declares the axis as well.
    Xc = collect(X)
    Xc[:, k] .= NaN
    rdc = ReturnsResult(; nx = nx, X = Xc)
    ew = EqualWeighted(; sets = sets)
    _, ewo, _ = PortfolioOptimisers.coverage_reduction(ew, rdc)
    @test ewo.sets.dict["ni"] == [nx[k]]
end

@testset "A departed name resolves in silence, and a typo still refuses" begin
    sets = UniverseSets(;
                        dict = Dict("nx" => nx[keep], "ni" => [nx[k]],
                                    "grp" => [nx[1], nx[k]]))
    # The name is on the counterpart axis, so it is known-good rather than mistyped: no
    # term is written, nothing is logged, and `strict` does not refuse.
    @test PortfolioOptimisers.estimator_to_val(Dict(nx[k] => 0.5), sets, nothing, nothing;
                                               strict = true) == zeros(length(keep))
    # A group whose departed members are all accounted for is silent, and its live members
    # still bind.
    @test PortfolioOptimisers.estimator_to_val(Dict("grp" => 0.3), sets, nothing, nothing;
                                               strict = true) == [0.3, 0.0, 0.0, 0.0]
    # A name on neither axis is what `strict` exists for, and it is refused as before.
    @test_throws ArgumentError PortfolioOptimisers.estimator_to_val(Dict("zz" => 0.5), sets,
                                                                    nothing, nothing;
                                                                    strict = true)
    # The relation is symmetric: resolving ON the axis, a name that stayed is skipped.
    @test PortfolioOptimisers.estimator_to_val(Dict(nx[k] => 0.5, nx[1] => 0.9), sets,
                                               nothing, "ni"; strict = true) == [0.5]
end

@testset "A constraint naming a departed asset no longer refuses under strict" begin
    # Resolution is what #911 is about, so each builder is asked directly, on the sets a
    # door leaves. Under `strict = true` every one of these raised an `ArgumentError` on a
    # name that was correct over the universe the caller was handed.
    sred = UniverseSets(; dict = Dict("nx" => nx[keep], "ni" => [nx[k]]))
    dep = Dict(nx[k] => 0.3)
    wbr = weight_bounds_constraints(WeightBoundsEstimator(; lb = 0, ub = dep), sred;
                                    N = length(keep), strict = true)
    @test all(iszero, wbr.lb)
    @test all(isone, wbr.ub)
    thr = threshold_constraints(ThresholdEstimator(; val = dep), sred; strict = true)
    @test all(iszero, thr.val)
    tnr = turnover_constraints(TurnoverEstimator(; w = fill(0.2, length(keep)), val = dep),
                               sred; strict = true)
    @test all(iszero, tnr.val)
    rkb = risk_budget_constraints(RiskBudgetEstimator(; val = dep), sred, "nx";
                                  N = length(keep), strict = true)
    @test length(rkb.val) == length(keep)
    # The same names on the same sets, one of them mistyped, is still refused: `strict`
    # keeps the job it exists for.
    @test_throws ArgumentError weight_bounds_constraints(WeightBoundsEstimator(; lb = 0,
                                                                               ub = Dict("zz" =>
                                                                                             0.3)),
                                                         sred; N = length(keep),
                                                         strict = true)

    # And end to end. The bound names the asset that leaves, `strict` is on, and the solve
    # reaches the hand-reduced oracle rather than an `ArgumentError`.
    sets = UniverseSets(; dict = Dict("nx" => nx))
    oracle = optimise(MeanRisk(;
                               opt = JuMPOptimiser(; pe = prk, slv = slv, bgt = 1,
                                                   wb = WeightBounds(; lb = 0, ub = 1))),
                      rdk)
    opt = JuMPOptimiser(; pe = prn, sets = sets, slv = slv, strict = true, bgt = 1,
                        wb = WeightBoundsEstimator(; lb = 0, ub = Dict(nx[k] => 0.3)))
    res = optimise(MeanRisk(; opt = opt), rd)
    @test length(res.w) == length(nx)
    @test iszero(res.w[k])
    @test isapprox(sum(res.w), 1; atol = 1e-8)
    @test isapprox(res.w[keep], oracle.w; rtol = 1e-5)
    optz = JuMPOptimiser(; pe = prn, sets = sets, slv = slv, strict = true, bgt = 1,
                         wb = WeightBoundsEstimator(; lb = 0, ub = Dict("zz" => 0.3)))
    @test_throws ArgumentError optimise(MeanRisk(; opt = optz), rd)
end

@testset "A precomputed linear constraint is refused by name, not by DimensionMismatch" begin
    # `port_opt_view(::LinearConstraint, i)` is deliberately the identity, because position
    # is the only link between a column of `A` and an asset. So the row survives the door at
    # its original width and meets a shorter weight vector. Say so at the seam.
    sets = UniverseSets(; dict = Dict("nx" => nx))
    lc = LinearConstraint(;
                          ineq = PartialLinearConstraint(; A = ones(1, length(nx)),
                                                         B = [1.0]))
    opt = JuMPOptimiser(; pe = prn, sets = sets, slv = slv, lcse = lc, bgt = 1,
                        wb = WeightBounds(; lb = 0, ub = 1))
    @test_throws DimensionMismatch optimise(MeanRisk(; opt = opt), rd)
    # The same row over the universe the door leaves is not this failure, and passes.
    lck = LinearConstraint(;
                           ineq = PartialLinearConstraint(; A = ones(1, length(keep)),
                                                          B = [1.0]))
    PortfolioOptimisers.assert_investable_constraint_width(lck, length(keep), "lcse")
    @test isnothing(PortfolioOptimisers.assert_investable_constraint_width(nothing,
                                                                           length(keep),
                                                                           "lcse"))
end

@testset "Every head that owns a sets declares the axis, and one that owns none is untouched" begin
    # The verb is written per type, so every head that carries a `UniverseSets` needs its
    # own line and the generic method must leave everything else alone. One assertion per
    # method, because a head that silently keeps the caller's sets refuses the name that
    # this whole path exists to accept.
    sets = UniverseSets(; dict = Dict("nx" => nx[keep]))
    ni = [nx[k]]
    mrk = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
    heads = (JuMPOptimiser(; pe = prk, sets = sets, slv = slv),
             HierarchicalOptimiser(; pe = prk, sets = sets),
             HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = prk, sets = sets)),
             HierarchicalEqualRiskContribution(;
                                               opt = HierarchicalOptimiser(; pe = prk,
                                                                           sets = sets)),
             SchurComplementHierarchicalRiskParity(;
                                                   opt = HierarchicalOptimiser(; pe = prk,
                                                                               sets = sets)),
             NestedClustered(; pe = prk, sets = sets, opti = mrk, opto = mrk),
             Stacking(; pe = prk, sets = sets, opti = [mrk], opto = mrk),
             SubsetResampling(; subset_size = 0.8, pe = prk, sets = sets, opt = mrk),
             InverseVolatility(; pe = prk, sets = sets), EqualWeighted(; sets = sets),
             RandomWeighted(; sets = sets),
             RiskBudgeting(; opt = JuMPOptimiser(; pe = prk, slv = slv),
                           rba = AssetRiskBudgeting(; sets = sets)),
             RelaxedRiskBudgeting(; opt = JuMPOptimiser(; pe = prk, slv = slv),
                                  rba = AssetRiskBudgeting(; sets = sets)))
    function head_sets(h)
        return if hasproperty(h, :rba)
            h.rba.sets
        elseif hasproperty(h, :sets) && isa(h.sets, UniverseSets)
            h.sets
        else
            h.opt.sets
        end
    end
    for h in heads
        @test head_sets(PortfolioOptimisers.non_investable_universe(h, ni)).dict["ni"] == ni
    end
    # A head that carries no sets is returned untouched by the generic method.
    @test PortfolioOptimisers.non_investable_universe(mrk, ni) === mrk
    # And an unnamed returns result mints nothing, because names are what the axis is.
    @test isempty(PortfolioOptimisers.non_investable_names(nothing, BitVector([1, 0, 1])))
    # The vector method of the width guard walks its elements.
    lck = LinearConstraint(;
                           ineq = PartialLinearConstraint(; A = ones(1, length(keep)),
                                                          B = [1.0]))
    @test isnothing(PortfolioOptimisers.assert_investable_constraint_width([lck, lck],
                                                                           length(keep),
                                                                           "gcarde"))
    lcn = LinearConstraint(;
                           eq = PartialLinearConstraint(; A = ones(1, length(nx)),
                                                        B = [1.0]))
    @test_throws DimensionMismatch PortfolioOptimisers.assert_investable_constraint_width([lcn],
                                                                                          length(keep),
                                                                                          "gcarde")
end

@testset "HighOrderFactorPriorEstimator reduces before the lift and expands its co-moments" begin
    # Issue #923. The lift squares the reach of a non-investable asset: one `NaN` loading row
    # makes a `NaN` band of `kron(M, M)`, and `kM * f_kt * transpose(kM)` carries it across
    # 369 of the 625 cokurtosis entries of a five-asset panel. `matrix_processing!` then
    # refused the whole fit with `ArgumentError: matrix contains Infs or NaNs`, which names
    # LAPACK rather than the asset that caused it.
    #
    # The gapped panel a delisting makes. `FactorPrior` reduces to the Coverage Universe and
    # expands, so its `rr.M` carries the `NaN` row that the lift squares.
    Xg = copy(X)
    Xg[141:end, k] .= NaN
    # The fourth-moment indices that name the non-investable asset, and its own row.
    kpairs = [(a - 1) * N + b for a in 1:N for b in 1:N if a == k || b == k]
    kmask = falses(N^2)
    kmask[kpairs] .= true

    pe = HighOrderFactorPriorEstimator()
    hop = prior(pe, Xg, F; dims = 1)
    hok = prior(pe, Xg[:, keep], F; dims = 1)

    # The carrier lives on the FULL asset universe, and the mask is still derivable from it.
    @test length(hop.mu) == N
    @test PortfolioOptimisers.investable_mask(hop) == BitVector([1, 1, 0, 1, 1])
    # The structure matrices are sized from the full asset count, which is what the
    # constructor validates the expanded `kt` against.
    @test size(hop.kt) == (N^2, N^2)
    @test size(hop.sk) == (N, N^2)
    @test size(hop.V) == (N, N)
    @test size(hop.L2) == size(hop.S2) == (div(N * (N + 1), 2), N^2)
    @test size(hop.D2) == (N^2, div(N * (N + 1), 2))

    # The `NaN` reaches exactly the fourth-moment indices of the non-investable asset, and
    # nothing else. That is the carrier `HighOrderPriorEstimator` makes on the same panel.
    @test [!isfinite(hop.kt[i, j]) for i in 1:(N ^ 2), j in 1:(N ^ 2)] ==
          [kmask[i] || kmask[j] for i in 1:(N ^ 2), j in 1:(N ^ 2)]
    @test count(!isfinite, hop.kt) == 369
    @test [!isfinite(hop.sk[i, j]) for i in 1:N, j in 1:(N ^ 2)] ==
          [i == k || kmask[j] for i in 1:N, j in 1:(N ^ 2)]
    @test count(!isfinite, hop.sk) == 61
    @test [!isfinite(hop.V[i, j]) for i in 1:N, j in 1:N] ==
          [i == k || j == k for i in 1:N, j in 1:N]
    @test count(!isfinite, hop.V) == 9

    # The oracle is the same fit with the non-investable asset removed by hand, and the
    # reduction of the returned carrier must reach it block for block, at 0.0.
    v = PortfolioOptimisers.port_opt_view(hop, keep)
    for f in (:mu, :sigma, :X, :kt, :sk, :V)
        @test all(isfinite, getproperty(v, f))
        @test getproperty(v, f) == getproperty(hok, f)
    end

    # The factor block sits on the factor axis, which the reduction does not touch, and the
    # two routes to the low order factor prior are still the same object.
    @test hop.f_pr.pr === hop.pr.f_pr
    @test hop.f_kt == hok.f_kt
    @test hop.f_sk == hok.f_sk
    @test hop.f_V == hok.f_V

    # Every co-moment configuration reduces and expands: the residual correction reads the
    # reconstruction error and the wrapped declaration, both of which follow the reduction,
    # and either estimator set to `nothing` drops its moment from both ends.
    for cpe in (HighOrderFactorPriorEstimator(; rsd = false),
                HighOrderFactorPriorEstimator(; ske = nothing),
                HighOrderFactorPriorEstimator(; kte = nothing))
        chop = prior(cpe, Xg, F; dims = 1)
        chok = prior(cpe, Xg[:, keep], F; dims = 1)
        cv = PortfolioOptimisers.port_opt_view(chop, keep)
        @test length(chop.mu) == N
        for f in (:mu, :sigma, :X)
            @test getproperty(cv, f) == getproperty(chok, f)
        end
        for f in (:kt, :sk, :V)
            a, b = getproperty(cv, f), getproperty(chok, f)
            @test isnothing(a) == isnothing(b)
            if !isnothing(a)
                @test all(isfinite, a)
                @test a == b
            end
        end
    end

    # The all-investable path is the path it was: the `nothing` sentinel reduces nothing,
    # expands nothing, and the co-moments are finite throughout.
    hoa = prior(pe, X, F; dims = 1)
    @test isnothing(PortfolioOptimisers.investable_mask(hoa))
    @test all(isfinite, hoa.kt)
    @test all(isfinite, hoa.sk)
    @test all(isfinite, hoa.V)
    @test size(hoa.kt) == (N^2, N^2)
end

# ---------------------------------------------------------------------------------------
# Issue #922: an entropy pooling view is built on the investable universe.
#
# A view is a dense linear form over the asset axis, and `0 * NaN` is `NaN`, so before this
# a view naming only LIVE assets came back an all-`NaN` constraint row and the solve failed
# naming the solver. The builders now receive a carrier reduced by `port_opt_view` and sets
# carrying the Non-Investable Axis, so a row is written over the investable columns alone.
#
# Nothing is expanded: an `epc` row runs over observations, and the moments come from the
# refit wrapped prior, which already carries the full-universe frame. The oracle is
# therefore the same fit with the dead column removed by hand, and the parity is exact.
# ---------------------------------------------------------------------------------------

# A real gapped panel: `c` delists after observation 150, in the returns and in the active
# mask alike, so `EmpiricalPrior` mints the `NaN` column itself.
Xd = copy(X)
damsk = trues(T, N)
Xd[151:end, k] .= NaN
damsk[151:end, k] .= false
rdd = ReturnsResult(; nx = nx, X = Xd,
                    pnl = AssetPanel(;
                                     pf = [NumericPanelField(; name = "mcap",
                                                             vals = ones(T, N))],
                                     amsk = damsk, emsk = damsk))
rddk = ReturnsResult(; nx = nx[keep], X = Xd[:, keep],
                     pnl = AssetPanel(;
                                      pf = [NumericPanelField(; name = "mcap",
                                                              vals = ones(T, length(keep)))],
                                      amsk = damsk[:, keep], emsk = damsk[:, keep]))
setsd = UniverseSets(; dict = Dict("nx" => nx))
setsdk = UniverseSets(; dict = Dict("nx" => nx[keep]))
epview = LinearConstraintEstimator(; val = "a == 0.001")

@testset "The counterpart axis sheds a group's departed members, before the spread" begin
    other = ["c"]
    led = String[]
    shed = PortfolioOptimisers.shed_departed_members
    # The survivors keep their order, and an empty counterpart axis is the identity that
    # records nothing.
    @test shed(["a", "c", "b"], other, led, "grp", "grp == 1") == ["a", "b"]
    @test length(led) == 1
    @test shed(["a", "b"], String[], led, "grp", "grp == 1") == ["a", "b"]
    @test length(led) == 1
    # A group that lost every member keeps the first of them, so the row it leaves names a
    # departed asset rather than nothing at all.
    @test shed(["c"], other, led, "grp", "grp == 1") == ["c"]
    @test occursin("lost every member", led[end])
    # A pair sheds jointly: a position goes when either of its names did, which is what
    # keeps the two lists the same length.
    function shed_pair(m1, m2, other, led)
        s = UniverseSets(;
                         dict = Dict("nx" => nx[keep], "ni" => ["c"], "p" => m1, "q" => m2))
        v = PortfolioOptimisers.ParsingResult(["(p, q)"], [1.0], "==", 0.1, "e")
        return shed(m1, m2,
                    PortfolioOptimisers.surviving_pair_positions(v, s, other, led, true))
    end
    @test shed_pair(["a", "b"], ["c", "d"], other, nothing) == (["b"], ["d"])
    @test shed_pair(["a", "c"], ["d", "e"], other, nothing) == (["a"], ["d"])
    # And an all-lost pair group keeps its first pair, on the same reasoning.
    @test shed_pair(["c"], ["c"], other, led) == (["c"], ["c"])
    @test led[end] == "the row `e`, whose group `(p, q)` lost every member"
    @test length(led) == 3
    # An empty counterpart axis is the identity for the pair form too, and records nothing.
    @test shed_pair(["a", "c"], ["d", "e"], String[], led) == (["a", "c"], ["d", "e"])
    @test length(led) == 3
    # The mean divides by the SURVIVING count, so the row still computes what its
    # right-hand side asserts. `group_mean = true` is the mean expansion.
    sred = UniverseSets(;
                        dict = Dict("nx" => nx[keep], "ni" => [nx[k]],
                                    "grp" => [nx[1], nx[k], nx[2]]))
    res = PortfolioOptimisers.replace_group_by_assets(parse_equation("grp == 0.05"), sred,
                                                      true)
    @test res.vars == [nx[1], nx[2]]
    @test res.coef == [0.5, 0.5]
    # The sum expansion repeats the coefficient over the survivors instead.
    res = PortfolioOptimisers.replace_group_by_assets(parse_equation("grp == 0.05"), sred,
                                                      false, true, false)
    @test res.coef == [1.0, 1.0]
    # A group that loses every member *is* a row naming a departed asset, so it expands to
    # one — not to nothing — and the counterpart rule drops the row whole, in silence, one
    # door later. Expanding to nothing would make it indistinguishable from a caller's
    # constant row, `1 == 0.004`, which must still be diagnosed.
    sall = UniverseSets(; dict = Dict("nx" => nx[keep], "ni" => [nx[k]], "grp" => [nx[k]]))
    res = PortfolioOptimisers.replace_group_by_assets(parse_equation("grp == 0.05"), sall,
                                                      true)
    @test res.vars == [nx[k]]
    @test isnothing(@test_logs PortfolioOptimisers.get_linear_constraints([res], sall;
                                                                          strict = true))
    # The constant row keeps its own diagnosis, under both settings of `strict`.
    const_row = parse_equation("1 == 0.004")
    @test isempty(const_row.vars)
    @test isnothing(@test_logs (:warn,) PortfolioOptimisers.get_linear_constraints([const_row],
                                                                                   sall))
    @test_throws IsZeroError PortfolioOptimisers.get_linear_constraints([const_row], sall;
                                                                        strict = true)
end

@testset "A row naming a departed asset is dropped whole, and a typo still names itself" begin
    sred = UniverseSets(; dict = Dict("nx" => nx[keep], "ni" => [nx[k]]))
    # The whole row goes, not the term: fitting `a + c == 0.05` as `a == 0.05` would assert
    # something the caller never wrote. Silent, and `strict` does not refuse.
    rows = parse_equation(["a + c == 0.05", "b == 0.02"])
    lcs = @test_logs PortfolioOptimisers.get_linear_constraints(rows, sred; strict = true)
    @test size(lcs.eq.A, 1) == 1
    @test lcs.eq.A[1, :] == [0.0, 1.0, 0.0, 0.0]
    @test lcs.eq.B == [0.02]
    # A name on neither axis is a typo, is reported, and now takes its row with it. One
    # warning, not two: the row never reaches the empty-row report.
    zz = parse_equation(["a + zz == 0.05"])
    @test isnothing(@test_logs (:warn,) PortfolioOptimisers.get_linear_constraints(zz,
                                                                                   sred))
    @test_throws ArgumentError PortfolioOptimisers.get_linear_constraints(zz, sred;
                                                                          strict = true)
    # The message states the failure alone. The warning adds what the library did, and the
    # unit differs by shape (#2719).
    @test !occursin("dropped",
                    PortfolioOptimisers.unknown_variable_msg("zz", nx[keep], "nx"))
    # A term: the warning says `term dropped`, and the strict error ends at the name (#2719).
    tarr = zeros(length(nx[keep]))
    tlog, = Test.collect_test_logs() do
        return PortfolioOptimisers.name_to_val!(nx[keep], Dict{String, Vector{String}}(),
                                                "zz", 0.1, tarr, false, "nx")
    end
    @test occursin("not in asset universe", only(tlog).message)
    @test endswith(only(tlog).message, "; term dropped")
    terr = try
        PortfolioOptimisers.name_to_val!(nx[keep], Dict{String, Vector{String}}(), "zz",
                                         0.1, tarr, true, "nx")
    catch e
        e
    end
    @test terr isa ArgumentError
    @test occursin("not in asset universe", terr.msg)
    @test !occursin("dropped", terr.msg)
end

@testset "The departure ledger records what a drop cost, and nothing when nobody collects" begin
    led = String[]
    @test isnothing(PortfolioOptimisers.record_non_investable_drop!(nothing, "x"))
    PortfolioOptimisers.record_non_investable_drop!(led, "the row `a == 1`")
    @test led == ["the row `a == 1`"]
    # A shed of nothing records nothing, so the all-investable path costs one comparison.
    PortfolioOptimisers.record_group_shed!(led, "grp", 0, 3, "grp == 1")
    @test length(led) == 1
    # Some members lost: the row survives, and the ledger counts them.
    PortfolioOptimisers.record_group_shed!(led, "grp", 1, 2, "grp == 1")
    @test occursin("1 departed member(s) of the group `grp`", led[2])
    # Every member lost: the row went, and the ledger says so instead.
    PortfolioOptimisers.record_group_shed!(led, "grp", 3, 0, "grp == 1")
    @test occursin("lost every member", led[3])
    @test isnothing(PortfolioOptimisers.record_group_shed!(nothing, "grp", 1, 1, "e"))
end

@testset "The entropy pooling door reduces, and no view is expanded back" begin
    prd = prior(EmpiricalPrior(), rdd)
    @test PortfolioOptimisers.investable_mask(prd) == BitVector([1, 1, 0, 1, 1])
    # The door hands back the Investable Mask itself, not the positions: it is what
    # `investable_prior` views at and what `expand_moment` writes back through, so a caller
    # that reduces and expands — the Black-Litterman family does both — needs nothing else.
    imsk, vsets, ni = PortfolioOptimisers.investable_views(prd, setsd)
    @test imsk == BitVector([1, 1, 0, 1, 1])
    @test findall(imsk) == keep
    @test ni == [nx[k]]
    @test vsets.dict["nx"] == nx[keep]
    @test vsets.dict["ni"] == [nx[k]]
    # The prior is viewed at the same mask, and the view is exact.
    vpr = PortfolioOptimisers.investable_prior(imsk, prd)
    @test vpr.mu == prd.mu[keep]
    @test vpr.sigma == prd.sigma[keep, keep]
    # The all-investable path returns its arguments untouched, and views nothing.
    prk2 = prior(EmpiricalPrior(), rddk)
    imskk, vsetsk, nik = PortfolioOptimisers.investable_views(prk2, setsdk)
    @test isnothing(imskk)
    @test vsetsk === setsdk
    @test isempty(nik)
    @test PortfolioOptimisers.investable_prior(imskk, prk2) === prk2
    # Sets that do not cover the fitted universe are named, not a BoundsError.
    @test_throws DimensionMismatch PortfolioOptimisers.investable_views(prd, setsdk)
    # No sets is no views, so there is nothing to reduce for.
    imskn, vsetsn, nin = PortfolioOptimisers.investable_views(prd, nothing)
    @test isnothing(imskn)
    @test isnothing(vsetsn)
    @test isempty(nin)
end

@testset "An entropy pooling view on live assets reaches the hand-reduced fit exactly" begin
    # This is the ticket's defect: on `dev` the row came back all-`NaN` and the solve raised
    # `ErrorException` blaming the caller's views. The parity is exact, not approximate,
    # because the reduction is a slice and the solve sees identical numbers.
    oracle = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(), mu_views = epview,
                                       sets = setsdk), rddk)
    gapped = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(), mu_views = epview,
                                       sets = setsd), rdd)
    @test gapped.w == oracle.w
    @test gapped.ens == oracle.ens
    @test gapped.kld == oracle.kld
    # The posterior lives on the full universe, and the departed asset keeps its `NaN`.
    @test length(gapped.mu) == N
    @test isnan(gapped.mu[k])
    @test PortfolioOptimisers.investable_mask(gapped) == BitVector([1, 1, 0, 1, 1])
    # The Meucci route takes the same door.
    moracle = prior(MeucciEntropyPoolingPrior(; pe = EmpiricalPrior(), mu_views = epview,
                                              sets = setsdk), rddk)
    mgapped = prior(MeucciEntropyPoolingPrior(; pe = EmpiricalPrior(), mu_views = epview,
                                              sets = setsd), rdd)
    @test mgapped.w == moracle.w
end

@testset "A view naming a departed asset drops its row, and strict does not refuse" begin
    oracle = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(), mu_views = epview,
                                       sets = setsdk), rddk)
    # The departed row goes; the live row is fitted, and the answer is the oracle's.
    both = LinearConstraintEstimator(; val = ["a == 0.001", "c == 0.002"])
    res = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(), mu_views = both, sets = setsd),
                rdd)
    @test res.w == oracle.w
    # `strict` refuses a typo and not a departure, which is the whole of the distinction.
    @test res.w ==
          prior(EntropyPoolingPrior(; pe = EmpiricalPrior(), mu_views = both, sets = setsd),
                rdd; strict = true).w
    typo = LinearConstraintEstimator(; val = ["a == 0.001", "zz == 0.002"])
    @test_throws ArgumentError prior(EntropyPoolingPrior(; pe = EmpiricalPrior(),
                                                         mu_views = typo, sets = setsd),
                                     rdd; strict = true)
    # A joint row goes whole rather than being fitted without its departed leg.
    joint = LinearConstraintEstimator(; val = "a + c == 0.001")
    viewless = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(), mu_views = joint,
                                         sets = setsd), rdd)
    @test viewless.kld == 0
    @test viewless.w == fill(1 / T, T)
    # A group sheds its departed member instead, and the surviving sum is the oracle.
    setsg = UniverseSets(; dict = Dict("nx" => nx, "grp" => [nx[1], nx[k]]))
    grouped = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(),
                                        mu_views = LinearConstraintEstimator(;
                                                                             val = "grp == 0.002"),
                                        sets = setsg), rdd)
    goracle = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(),
                                        mu_views = LinearConstraintEstimator(;
                                                                             val = "a == 0.002"),
                                        sets = setsdk), rddk)
    @test grouped.w == goracle.w
end

@testset "A held member expands whatever shape it comes in (#1912)" begin
    # The record of a fold lives on the caller's universe, because the next fold reads its held
    # weights. The oracle is the same prediction over the hand-reduced universe.
    kw = (; hwd = SelfFinancingDrift(), store_weight_path = true)
    # A weight vector, and the path it drifts along.
    res = optimise(InverseVolatility(; pe = prn), rd)
    resk = optimise(InverseVolatility(; pe = prk), rdk)
    hw = predict(res, rd; kw...).hw
    hwk = predict(resk, rdk; kw...).hw
    @test hw.w0 == res.w
    @test hw.w0[keep] == hwk.w0
    @test hw.w[keep] == hwk.w
    @test iszero(hw.w[k])
    @test hw.U[:, keep] == hwk.U
    @test all(iszero, hw.U[:, k])
    @test size(hw.U) == (T, N)
    # A population of weight vectors expands member by member, and so do its paths.
    lb = Frontier(; N = 3)
    mk(pe) = MeanRisk(;
                      opt = JuMPOptimiser(; pe = pe, slv = slv,
                                          ret = ArithmeticReturn(;
                                                                 settings = JuMPReturnsSettings(;
                                                                                                lb = lb))))
    resp = optimise(mk(prn), rd)
    respk = optimise(mk(prk), rdk)
    hwp = predict(resp, rd; kw...).hw
    hwpk = predict(respk, rdk; kw...).hw
    @test length(hwp.w) == length(hwp.U) == length(hwp.w0) == 3
    # The two solves read the same data through different paths, so the solver can stop at
    # different iterates within its tolerance. One CI host misses by a relative norm of
    # 4.03e-5 on the first member.
    for i in 1:3
        @test isapprox(hwp.w0[i][keep], hwpk.w0[i]; rtol = 1e-4)
        @test isapprox(hwp.w[i][keep], hwpk.w[i]; rtol = 1e-4)
        @test iszero(hwp.w[i][k])
        @test isapprox(hwp.U[i][:, keep], hwpk.U[i]; rtol = 1e-4)
        @test all(iszero, hwp.U[i][:, k])
    end
    # A fold that stores no path has none to expand.
    @test isnothing(predict(res, rd; hwd = SelfFinancingDrift()).hw.U)
end

@testset "A prior reference to a departed asset drops its row whole (#1912)" begin
    # A mean view referring to the prior of a departed asset goes, as a written-out name does.
    mref = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(),
                                     mu_views = LinearConstraintEstimator(;
                                                                          val = "a == 1.5*prior(c)"),
                                     sets = setsd), rdd)
    @test mref.kld == 0
    @test mref.w == fill(1 / T, T)
    # A second reference that resolves is no unknown name (#3021).
    mref2 = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(),
                                      mu_views = LinearConstraintEstimator(;
                                                                           val = "a == prior(b) + prior(c)"),
                                      sets = setsd), rdd; strict = true)
    @test mref2.kld == 0
    # So does a correlation view whose prior reference names one, singly or as a group.
    # A plain pair that names one does too, and `strict = true` refuses none of them (#3021).
    for v in ("(a, b) == 0.5*prior(a, c)", "(a, c) == 0.5"), strict in (false, true)
        cref = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(),
                                         rho_views = LinearConstraintEstimator(; val = v),
                                         sets = setsd), rdd; strict = strict)
        @test cref.kld == 0
        @test cref.w == fill(1 / T, T)
    end
    setsgd = UniverseSets(;
                          dict = Dict("nx" => nx, "gA" => [nx[k]], "gB" => [nx[2]],
                                      "gC" => [nx[1]]))
    gref = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(),
                                     rho_views = LinearConstraintEstimator(;
                                                                           val = "(gC, gB) == 0.5*prior(gA, gB)"),
                                     sets = setsgd), rdd)
    @test gref.kld == 0
    @test gref.w == fill(1 / T, T)
    # So does a view of references alone, in each family. A departure never raises, and the
    # one report names the row once (#3021).
    lce(v) = LinearConstraintEstimator(; val = v)
    lin = ("prior(c) == 0.01", "prior(a) + prior(c) == 0.01")
    pairs = ("prior(a, c) == 0.1", "prior(a, b) + prior(b, c) == 0.1")
    EP, MEP = EntropyPoolingPrior, MeucciEntropyPoolingPrior
    for (Es, fam, group, vs) in
        (((EP, MEP), :mu_views, lce, lin), ((EP, MEP), :sigma_views, lce, lin),
         ((EP, MEP), :sk_views, lce, lin), ((EP, MEP), :kt_views, lce, lin),
         ((EP, MEP), :cov_views, lce, pairs), ((EP, MEP), :rho_views, lce, pairs),
         ((EP, MEP), :var_views, v -> ValueatRiskView(; views = lce(v), alpha = 0.1), lin),
         ((EP, MEP), :cvar_views,
          v -> ConditionalValueatRiskView(; views = lce(v), alpha = 0.1), lin),
         ((EP,), :evar_views, v -> EntropicValueatRiskView(; views = lce(v), alpha = 0.1),
          lin),
         ((EP,), :rlvar_views,
          v -> RelativisticValueatRiskView(; views = lce(v), alpha = 0.1), lin)), E in Es,
        v in vs, strict in (false, true)

        # The dual solve of `EntropyPoolingPrior` takes no tail view below level one.
        opt = E === EP ? (; opt = JuMPEntropyPooling(; slv = slv)) : (;)
        pe = E(; pe = EmpiricalPrior(), sets = setsd, fam => group(v), opt...)
        logs, pr = Test.collect_test_logs() do
            return prior(pe, rdd; strict = strict)
        end
        @test pr.kld == 0
        @test pr.w == fill(1 / T, T)
        @test length(logs) == 1
        @test logs[1].level == Logging.Warn
        @test count("the row `prior(", string(logs[1].message)) == 1
    end
end

@testset "The door reports once, naming its own process and what the departure cost" begin
    # A standalone prior fit used to say nothing at all: only an optimisation door
    # announced. It now names itself, and the casualties its departures caused.
    both = LinearConstraintEstimator(; val = ["a == 0.001", "c == 0.002"])
    logs, _ = Test.collect_test_logs() do
        return prior(EntropyPoolingPrior(; pe = EmpiricalPrior(), mu_views = both,
                                         sets = setsd), rdd)
    end
    msgs = [string(l.message) for l in logs]
    @test length(msgs) == 1
    @test occursin("entropy pooling fit", msgs[1])
    @test occursin("[\"c\"]", msgs[1])
    @test occursin("the row `c == 0.002`", msgs[1])
    @test logs[1].level == Logging.Info
    # A departure that takes the LAST view changes the model rather than trimming it, so
    # the one report is raised to a warning and says the posterior is unconditioned.
    joint = LinearConstraintEstimator(; val = "a + c == 0.001")
    logs, _ = Test.collect_test_logs() do
        return prior(EntropyPoolingPrior(; pe = EmpiricalPrior(), mu_views = joint,
                                         sets = setsd), rdd)
    end
    @test length(logs) == 1
    @test logs[1].level == Logging.Warn
    @test occursin("no view row", string(logs[1].message))
    # A shed group is counted rather than named: the departed asset is named once already.
    setsg = UniverseSets(; dict = Dict("nx" => nx, "grp" => [nx[1], nx[k]]))
    logs, _ = Test.collect_test_logs() do
        return prior(EntropyPoolingPrior(; pe = EmpiricalPrior(),
                                         mu_views = LinearConstraintEstimator(;
                                                                              val = "grp == 0.002"),
                                         sets = setsg), rdd)
    end
    @test occursin("1 departed member(s) of the group `grp`", string(logs[1].message))
    # The all-investable path says nothing, and pays nothing.
    logs, _ = Test.collect_test_logs() do
        return prior(EntropyPoolingPrior(; pe = EmpiricalPrior(), mu_views = epview,
                                         sets = setsdk), rddk)
    end
    @test isempty(logs)
end

@testset "announce_non_investable names the process and the consequence it is given" begin
    logs, _ = Test.collect_test_logs() do
        return PortfolioOptimisers.announce_non_investable(["c"], ["the row `x`"],
                                                           "widget fit", "Nothing breaks.")
    end
    msg = string(logs[1].message)
    @test occursin("excluded from this widget fit", msg)
    @test occursin("Nothing breaks.", msg)
    @test occursin("Dropped over them: the row `x`.", msg)
    @test logs[1].level == Logging.Info
    # The optimisation door's wording is the default, so it reads as it always did.
    logs, _ = Test.collect_test_logs() do
        return PortfolioOptimisers.announce_non_investable(["c"])
    end
    @test occursin("excluded from this optimisation", string(logs[1].message))
    @test !occursin("Dropped over them", string(logs[1].message))
    # Nothing left, nothing said.
    logs, _ = Test.collect_test_logs() do
        return PortfolioOptimisers.announce_non_investable(String[], ["the row `x`"])
    end
    @test isempty(logs)
end

@testset "A prior reference and a pair group shed their departed members too" begin
    setsp = UniverseSets(; dict = Dict("nx" => nx, "grp" => [nx[1], nx[k]]))
    # `prior(grp)` expands exactly as the plain group does, and sheds the same members
    # before its coefficient is spread, so the reference resolves over the survivors.
    res = PortfolioOptimisers.replace_group_by_assets(parse_equation("prior(grp) + b == 0.002"),
                                                      UniverseSets(;
                                                                   dict = Dict("nx" =>
                                                                                   nx[keep],
                                                                               "ni" =>
                                                                                   [nx[k]],
                                                                               "grp" =>
                                                                                   [nx[1],
                                                                                    nx[k]])),
                                                      false, true, false)
    @test "prior($(nx[1]))" ∈ res.vars
    @test "prior($(nx[k]))" ∉ res.vars
    # A pair group sheds jointly, so the two sides stay the same length and every surviving
    # pair still names two live assets.
    sredp = UniverseSets(;
                         dict = Dict("nx" => nx[keep], "ni" => [nx[k]],
                                     "gA" => [nx[1], nx[k]], "gB" => [nx[2], nx[4]]))
    res = PortfolioOptimisers.replace_group_by_assets(parse_equation("(gA, gB) == 0.1"),
                                                      sredp, false, true, true)
    @test res.vars == ["([$(nx[1])], [$(nx[2])])"]
    # And end to end: a correlation view over groups, one of whose members delisted, equals
    # the same view stated over the survivors on the hand-reduced panel.
    setsg = UniverseSets(;
                         dict = Dict("nx" => nx, "gA" => [nx[1], nx[k]],
                                     "gB" => [nx[2], nx[4]]))
    setsgk = UniverseSets(; dict = Dict("nx" => nx[keep], "gA" => [nx[1]], "gB" => [nx[2]]))
    rv = LinearConstraintEstimator(; val = "(gA, gB) == 0.1")
    gapped = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(), rho_views = rv,
                                       sets = setsg), rdd)
    oracle = prior(EntropyPoolingPrior(; pe = EmpiricalPrior(), rho_views = rv,
                                       sets = setsgk), rddk)
    @test gapped.w == oracle.w
    # The pairs of groups of one view match by position. `c` left, so `(p, q)` lost its second
    # position and `(r, s)` its third. The first alone holds a pair and its own reference, so
    # the view states `(a, b) == prior(a, d)` and nothing on `(d, e)` (#3061).
    sp = UniverseSets(;
                      dict = Dict("nx" => nx, "p" => ["a", "c", "d"],
                                  "q" => ["b", "a", "e"], "r" => ["a", "b", "d"],
                                  "s" => ["d", "e", "c"]))
    spk = UniverseSets(; dict = Dict("nx" => nx[keep]))
    for EP in (EntropyPoolingPrior, MeucciEntropyPoolingPrior),
        fam in (:cov_views, :rho_views),
        ref in ("prior(%)", "0.5*prior(%)", "abs(prior(%))")

        fit(v, s, rd) = prior(EP(; sets = s, fam => LinearConstraintEstimator(; val = v)),
                              rd)
        group = fit("(p, q) == $(replace(ref, "%" => "r, s"))", sp, rdd)
        named = fit("(a, b) == $(replace(ref, "%" => "a, d"))", spk, rddk)
        @test named.kld > 1e-6
        @test group.w ≈ named.w rtol = 1e-10
    end
end

# ---------------------------------------------------------------------------------------
# Issue #921: the Black-Litterman family reduces once at its entry and expands its
# posterior back to the full universe.
#
# A view is a dense linear form over the asset axis, and `0 * NaN` is `NaN`, so before this
# a departed asset poisoned `omega` and with it every entry of both posteriors — under a
# view naming only LIVE assets exactly as thoroughly as under one naming the asset that
# left. #919 measured all four members on `dev`: `BlackLittermanPrior` returned an
# all-`NaN` result whose Investable Mask was empty, and the other three raised an unnamed
# `ArgumentError` or `BoundsError` from LAPACK, the regression or `posdef!`.
#
# Unlike the entropy pooling family, this one owes an EXPANSION: an `epc` row runs over
# observations, but a Black-Litterman posterior is a moment pair over the reduced assets,
# and the contract is that a prior result lives on the full asset universe.
#
# The oracle throughout is the same fit with the dead column removed by hand.
# ---------------------------------------------------------------------------------------

# The family needs factors, which `rdd` does not carry.
rddf = ReturnsResult(; nx = nx, X = Xd, nf = nf, F = F,
                     pnl = AssetPanel(;
                                      pf = [NumericPanelField(; name = "mcap",
                                                              vals = ones(T, N))],
                                      amsk = damsk, emsk = damsk))
rddfk = ReturnsResult(; nx = nx[keep], X = Xd[:, keep], nf = nf, F = F,
                      pnl = AssetPanel(;
                                       pf = [NumericPanelField(; name = "mcap",
                                                               vals = ones(T, length(keep)))],
                                       amsk = damsk[:, keep], emsk = damsk[:, keep]))
setsdf = UniverseSets(; dict = Dict("nx" => nx, "nf" => nf))
setsdfk = UniverseSets(; dict = Dict("nx" => nx[keep], "nf" => nf))
blview = LinearConstraintEstimator(; val = ["a == 0.001", "b == 0.0008"])
blfview = LinearConstraintEstimator(; val = ["f1 == 0.002", "f2 == 0.001"])

@testset "A Black-Litterman view on live assets reaches the hand-reduced fit exactly" begin
    # This is the ticket's defect. On `dev` the gapped fit came back all-`NaN` with an empty
    # Investable Mask, and said nothing at all about it. The parity is exact, not
    # approximate, because the reduction is a slice and the master equations see identical
    # numbers.
    oracle = prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = blview,
                                       sets = setsdfk), rddfk)
    gapped = prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = blview,
                                       sets = setsdf), rddf)
    @test gapped.mu[keep] == oracle.mu
    @test gapped.sigma[keep, keep] == oracle.sigma
    # The posterior lives on the full universe, and the departed asset keeps its `NaN`, so
    # the next layer derives the same mask this one did.
    @test length(gapped.mu) == N
    @test isnan(gapped.mu[k])
    @test isnan(gapped.sigma[k, k])
    @test PortfolioOptimisers.investable_mask(gapped) == BitVector([1, 1, 0, 1, 1])
    # The reduction takes columns and never rows, so the observation axis is untouched and
    # the wrapped weighting still describes the rows of the returned `X`.
    @test size(gapped.X) == (T, N)
end

@testset "A Black-Litterman row naming a departed asset goes whole, and strict does not refuse" begin
    oracle = prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = blview,
                                       sets = setsdfk), rddfk)
    both = LinearConstraintEstimator(; val = ["a == 0.001", "b == 0.0008", "c == 0.002"])
    res = prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = both, sets = setsdf),
                rddf)
    @test res.mu[keep] == oracle.mu
    # `strict` refuses a typo and not a departure, which is the whole of the distinction.
    @test res.mu[keep] ==
          prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = both, sets = setsdf),
                rddf; strict = true).mu[keep]
    typo = LinearConstraintEstimator(; val = ["a == 0.001", "zz == 0.002"])
    @test_throws ArgumentError prior(BlackLittermanPrior(; pe = EmpiricalPrior(),
                                                         views = typo, sets = setsdf), rddf;
                                     strict = true)
    # A joint row goes whole rather than being fitted without its departed leg: `a + c`
    # assembled without `c` would assert `a == 0.001`, which the caller never wrote.
    joint = LinearConstraintEstimator(; val = ["a + c == 0.001", "b == 0.0008"])
    jref = prior(BlackLittermanPrior(; pe = EmpiricalPrior(),
                                     views = LinearConstraintEstimator(;
                                                                       val = ["b == 0.0008"]),
                                     sets = setsdfk), rddfk)
    @test prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = joint, sets = setsdf),
                rddf).mu[keep] == jref.mu
    # A per-view confidence vector keeps its alignment across the dropped row: the dropped
    # index joins `excl`, so `remove_excl_views` drops the matching entry.
    cnf = LinearConstraintEstimator(; val = ["c == 0.002", "a == 0.001", "b == 0.0008"])
    cref = prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = blview,
                                     sets = setsdfk, views_conf = [0.2, 0.7]), rddfk)
    @test prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = cnf, sets = setsdf,
                                    views_conf = [0.9, 0.2, 0.7]), rddf).mu[keep] == cref.mu
    # A group sheds its departed member before the coefficient is spread, so the mean
    # divides by the SURVIVING count.
    setsg = UniverseSets(; dict = Dict("nx" => nx, "nf" => nf, "grp" => [nx[1], nx[k]]))
    grouped = prior(BlackLittermanPrior(; pe = EmpiricalPrior(),
                                        views = LinearConstraintEstimator(;
                                                                          val = "grp == 0.002"),
                                        sets = setsg), rddf)
    goracle = prior(BlackLittermanPrior(; pe = EmpiricalPrior(),
                                        views = LinearConstraintEstimator(;
                                                                          val = "a == 0.002"),
                                        sets = setsdfk), rddfk)
    @test grouped.mu[keep] == goracle.mu
end

@testset "A departure that takes the last view leaves the wrapped prior, and warns" begin
    # ADR 0125's singled-out case: nothing is left to condition on, so the posterior is the
    # wrapped prior and the caller is told, because they have no other way to learn it.
    wrapped = prior(EmpiricalPrior(), rddf)
    onlyc = LinearConstraintEstimator(; val = "c == 0.002")
    viewless = prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = onlyc,
                                         sets = setsdf), rddf)
    @test all(isequal(0), filter(isfinite, viewless.mu .- wrapped.mu))
    @test all(isequal(0), filter(isfinite, viewless.sigma .- wrapped.sigma))
    @test isnan(viewless.mu[k])
    logs, _ = Test.collect_test_logs() do
        return prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = onlyc,
                                         sets = setsdf), rddf)
    end
    warns = filter(l -> l.level == Logging.Warn, logs)
    @test length(warns) == 1
    @test occursin("no view at all", warns[1].message)
    @test occursin("its wrapped prior", warns[1].message)
    @test occursin("the view row `c == 0.002`", warns[1].message)
    #=
    A view set emptied any OTHER way is the same answer, and no longer a refusal. What
    emptied it does not change what is left to condition on. The refusal that stood here
    could not tell a typo from a name that is simply outside the universe THIS fit was
    handed — a cluster of a nested optimisation, a subset of a resampling — and it killed
    the second along with the first.
    =#
    typo = LinearConstraintEstimator(; val = "zz == 0.002")
    mistyped = prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = typo,
                                         sets = setsdf), rddf)
    @test all(isequal(0), filter(isfinite, mistyped.mu .- wrapped.mu))
    @test all(isequal(0), filter(isfinite, mistyped.sigma .- wrapped.sigma))
    @test isnan(mistyped.mu[k])
    # The name is still reported where it is met, and `strict` still refuses it there. That
    # is the report that names the cause; the refusal removed above named only the symptom.
    @test_throws ArgumentError prior(BlackLittermanPrior(; pe = EmpiricalPrior(),
                                                         views = typo, sets = setsdf), rddf;
                                     strict = true)
    #=
    The two view-free cases are announced differently, because they are different news. A
    departure emptying the set is ADR 0125's singled-out case and speaks in the departure's
    words, above. Nothing departed here — `zz` is a typo — so the ledger is empty, the
    departure of `c` is reported as the ordinary trim it is, and the view-free fit gets a
    warning of its own.
    =#
    logs, _ = Test.collect_test_logs() do
        return prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = typo,
                                         sets = setsdf), rddf)
    end
    viewless_warns = filter(l -> l.level == Logging.Warn &&
                                 occursin("no view at all", l.message), logs)
    @test length(viewless_warns) == 1
    @test occursin("the unconditioned one", viewless_warns[1].message)
    @test !occursin("its wrapped prior", viewless_warns[1].message)
end

@testset "A precomputed view matrix over a gapped universe is refused by name" begin
    # A precomputed `P` resolves no name, so there is no way to tell which of its rows the
    # departed asset belonged to and no way to reduce it. Left alone this is the ticket's
    # defect, unfixed and silent, so it refuses instead.
    pre = PortfolioOptimisers.BlackLittermanViews(; P = [1.0 0 0 0 0; 0 1 0 0 0],
                                                  Q = [0.001, 0.0008])
    @test_throws ArgumentError prior(BlackLittermanPrior(; pe = EmpiricalPrior(),
                                                         views = pre), rddf)
    # And it says nothing on a universe with no gap in it, which is the path it was.
    prek = PortfolioOptimisers.BlackLittermanViews(; P = [1.0 0 0 0; 0 1 0 0],
                                                   Q = [0.001, 0.0008])
    @test all(isfinite,
              prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = prek), rddfk).mu)
end

@testset "The three factor-view members reduce their asset side and expand it back" begin
    # These three write their views on the FACTOR axis, so no view row can be dropped for a
    # departed asset and the counterpart axis never bites. What a departure poisons is the
    # asset side, and it poisons all of it.
    #
    # `BayesianBlackLittermanPrior` inverts the asset covariance twice, so on `dev` this
    # raised an unnamed `ArgumentError` out of LAPACK.
    bo = prior(BayesianBlackLittermanPrior(; pe = FactorPrior(), views = blfview,
                                           sets = setsdfk), rddfk)
    bg = prior(BayesianBlackLittermanPrior(; pe = FactorPrior(), views = blfview,
                                           sets = setsdf), rddf)
    @test isapprox(bg.mu[keep], bo.mu; rtol = 1e-12)
    @test isapprox(bg.sigma[keep, keep], bo.sigma; rtol = 1e-12)
    # The factor block is not expanded, because the reduction never touched the factor axis.
    @test bg.f_pr.mu == bo.f_pr.mu
    # The wrapper forwards the residual declaration of its wrapped estimator (#1912). The
    # high order factor prior takes the residual block off the covariance before it forms
    # the residual cokurtosis, so the cokurtosis does not depend on whether the wrapped
    # factor prior added the block. Without the declaration, the block stays in the
    # covariance and the two cokurtoses differ at order one.
    hkt(rsd) = prior(HighOrderFactorPriorEstimator(;
                                                   pe = BayesianBlackLittermanPrior(;
                                                                                    pe = FactorPrior(;
                                                                                                     rsd = rsd),
                                                                                    views = blfview,
                                                                                    sets = setsdf)),
                     rd).kt
    @test isapprox(hkt(true), hkt(false); rtol = 1e-4)
    @test !isapprox(hkt(true),
                    prior(HighOrderFactorPriorEstimator(;
                                                        pe = BayesianBlackLittermanPrior(;
                                                                                         pe = FactorPrior(),
                                                                                         views = blfview,
                                                                                         sets = setsdf),
                                                        rsd = false), rd).kt; rtol = 0.1)
    @test length(bg.mu) == N
    @test isnan(bg.mu[k])
    @test PortfolioOptimisers.investable_mask(bg) == BitVector([1, 1, 0, 1, 1])

    # `FactorBlackLittermanPrior` wraps a FACTOR prior, so there is no asset-side prior
    # result to read a mask off: the gap arrives in `X` itself and `coverage_mask` reads it,
    # panel included. On `dev` the `NaN` column reached `StepwiseRegression`, which selected
    # zero factors and raised `BoundsError … at index [1:200, [0]]`.
    fo = prior(FactorBlackLittermanPrior(; views = blfview, sets = setsdfk), rddfk)
    fg = prior(FactorBlackLittermanPrior(; views = blfview, sets = setsdf), rddf)
    @test fg.mu[keep] == fo.mu
    @test fg.sigma[keep, keep] == fo.sigma
    # Every asset-axis block it produced goes back: the loadings, the intercept and the
    # reconstruction, not only the moment pair.
    @test fg.rr.M[keep, :] == fo.rr.M
    @test fg.rr.b[keep] == fo.rr.b
    @test fg.X[:, keep] == fo.X
    @test all(isnan, fg.rr.M[k, :])
    @test size(fg.X) == (T, N)
    # `chol` factorises `sigma`, and a `NaN` frame has no factorisation, so it is dropped on
    # the gapped path and kept on the clean one.
    @test isnothing(fg.chol)
    @test !isnothing(fo.chol)

    # `AugmentedBlackLittermanPrior` stacks `[assets; factors]`, so the reduction applies to
    # the asset half and the truncation back to it is where the expansion goes.
    ao = prior(AugmentedBlackLittermanPrior(; a_views = blview, f_views = blfview,
                                            sets = setsdfk), rddfk)
    ag = prior(AugmentedBlackLittermanPrior(; a_views = blview, f_views = blfview,
                                            sets = setsdf), rddf)
    @test ag.mu[keep] == ao.mu
    @test ag.sigma[keep, keep] == ao.sigma
    @test ag.f_pr.mu == ao.f_pr.mu
    @test ag.rr.M[keep, :] == ao.rr.M
    @test isnan(ag.mu[k])
    @test size(ag.X) == (T, N)
    # Its asset half drops a departed row whole, like the plain member's.
    withc = LinearConstraintEstimator(; val = ["a == 0.001", "b == 0.0008", "c == 0.002"])
    @test prior(AugmentedBlackLittermanPrior(; a_views = withc, f_views = blfview,
                                             sets = setsdf), rddf).mu[keep] == ao.mu
    # When the departure empties the ASSET half, the stack does NOT collapse to the prior:
    # the factor views the departure never touched still condition the joint posterior, so
    # the answer moves with them.
    onlyc = LinearConstraintEstimator(; val = "c == 0.002")
    emptied = prior(AugmentedBlackLittermanPrior(; a_views = onlyc, f_views = blfview,
                                                 sets = setsdf), rddf)
    other = prior(AugmentedBlackLittermanPrior(; a_views = onlyc,
                                               f_views = LinearConstraintEstimator(;
                                                                                   val = ["f1 == 0.01"]),
                                               sets = setsdf), rddf)
    @test all(isfinite, emptied.mu[keep])
    @test isnan(emptied.mu[k])
    @test !isapprox(emptied.mu[keep], other.mu[keep])
end

@testset "The Black-Litterman all-investable path is the path it was" begin
    # No mask, no reduction, no expansion, no message. `expand_moment`'s `nothing` methods
    # are the identity, so the gap-free fit allocates nothing for a contract it does not use.
    logs, res = Test.collect_test_logs() do
        return prior(BlackLittermanPrior(; pe = EmpiricalPrior(), views = blview,
                                         sets = setsdfk), rddfk)
    end
    @test isnothing(PortfolioOptimisers.investable_mask(res))
    @test isempty(filter(l -> occursin("left the investable universe", string(l.message)),
                         logs))
    # The same holds one member along, where the announcement reads its names off the sets.
    @test isempty(PortfolioOptimisers.investable_universe_names(setsdfk, nothing))
    @test PortfolioOptimisers.investable_universe_names(setsdf,
                                                        BitVector([1, 1, 0, 1, 1])) ==
          [nx[k]]
    # An estimator whose views land on the factor axis need state no asset universe at all,
    # and one that has not stated one has named nobody to report.
    @test isempty(PortfolioOptimisers.investable_universe_names(nothing,
                                                                BitVector([1, 1, 0, 1, 1])))
    # And a universe of the wrong length is the same silence, not a refusal: this reads
    # names for a message, and refusing a message is not its job.
    @test isempty(PortfolioOptimisers.investable_universe_names(setsdfk,
                                                                BitVector([1, 1, 0, 1, 1])))
end

@testset "An augmented prior whose two view halves both resolve to nothing is the stacked prior (#1912)" begin
    # Neither half keeps a row, so the joint posterior is the joint prior and not the
    # empty-view algebra, which would widen the covariance by `tau`.
    typo = LinearConstraintEstimator(; val = "zz == 0.002")
    ftypo = LinearConstraintEstimator(; val = "zzf == 0.002")
    pe = AugmentedBlackLittermanPrior(; a_views = typo, f_views = ftypo, sets = setsdf)
    pa = prior(pe, rddf)
    ref = prior(AugmentedBlackLittermanPrior(; a_views = blview, f_views = blfview,
                                             sets = setsdf), rddf)
    @test size(pa.mu) == size(ref.mu)
    @test isnan(pa.mu[k])
    # The oracle is the stack with no view at all: the asset prior, fitted on the hand-reduced
    # returns, and the factor prior. The empty-view algebra would answer `(1 + tau) * sigma`.
    ao = prior(EmpiricalPrior(), rddfk)
    fo = prior(EmpiricalPrior(), F)
    @test pa.mu[keep] ≈ ao.mu
    @test pa.sigma[keep, keep] ≈ ao.sigma
    @test pa.f_pr.mu ≈ fo.mu
    @test pa.f_pr.sigma ≈ fo.sigma
    @test !isapprox(pa.sigma[keep, keep], (1 + inv(T)) * ao.sigma)
    # Views that resolve to rows do move the answer off this stack.
    @test !isapprox(ref.sigma[keep, keep], ao.sigma)
end

@testset "The Black-Litterman collapse and the empty view block on their own terms" begin
    mu = [0.1, 0.2]
    sigma = [1.0 0.2; 0.2 1.0]
    # No view is the prior pair itself, and NOT the empty-view algebra: `vanilla_posteriors`
    # adds the estimation-error term, so an empty `P` would answer `(1 + tau) * sigma`, a
    # wider covariance produced by views that no longer exist.
    pmu, psigma = PortfolioOptimisers.vanilla_posteriors(nothing, mu, sigma)
    @test pmu === mu
    @test psigma == sigma
    # The covariance is a copy, because every caller hands it to `matrix_processing!`, which
    # writes in place, and the prior result must not be mutated under a caller holding it.
    @test psigma !== sigma
    psigma[1, 1] = 99
    @test sigma[1, 1] == 1.0
    # The empty block is `0 x n`, so the stack it joins carries no phantom view.
    P, Q, omega = PortfolioOptimisers.bl_view_block(nothing, 2, Float64)
    @test size(P) == (0, 2)
    @test isempty(Q)
    @test size(omega) == (0, 0)
    # The stacked products the augmented member forms are all well defined over it.
    @test size(transpose(P) * (omega \ P)) == (2, 2)
    @test all(iszero, transpose(P) * (omega \ P))
    blp = PortfolioOptimisers.BlackLittermanViewSystem([1.0 0.0], [0.5], 0.01,
                                                       Diagonal([0.1]), nothing)
    @test PortfolioOptimisers.bl_view_block(blp, 2, Float64) === (blp.P, blp.Q, blp.omega)
end

@testset "reduce_columns is the inverse of expand_columns" begin
    A = [1.0 2.0 3.0; 4.0 5.0 6.0]
    msk = BitVector([1, 0, 1])
    @test PortfolioOptimisers.reduce_columns(A, msk) == [1.0 3.0; 4.0 6.0]
    # A copy, not a view: the block goes on to a regression.
    @test isa(PortfolioOptimisers.reduce_columns(A, msk), Matrix)
    # The round trip restores the covered columns and marks the rest.
    B = PortfolioOptimisers.expand_columns(PortfolioOptimisers.reduce_columns(A, msk), msk)
    @test B[:, msk] == A[:, msk]
    @test all(isnan, B[:, 2])
    # `nothing` is the identity on both halves, and the same object comes back.
    @test PortfolioOptimisers.reduce_columns(A, nothing) === A
    @test PortfolioOptimisers.expand_columns(A, nothing) === A
end

@testset "A prior estimator reduces its own per-asset weights" begin
    # `pe.w` is per-asset configuration written against the caller's full universe, and it
    # meets a reduced axis for the same reason a per-asset bound does. Unsliced it raises a
    # bare `DimensionMismatch` from a matrix product that names no asset.
    w = fill(1 / N, N)
    fo = prior(FactorBlackLittermanPrior(; views = blfview, sets = setsdfk, l = 1,
                                         w = fill(1 / N, length(keep))), rddfk)
    fg = prior(FactorBlackLittermanPrior(; views = blfview, sets = setsdf, l = 1, w = w),
               rddf)
    @test fg.mu[keep] == fo.mu
    ao = prior(AugmentedBlackLittermanPrior(; a_views = blview, f_views = blfview,
                                            sets = setsdfk, l = 1,
                                            w = fill(1 / N, length(keep))), rddfk)
    ag = prior(AugmentedBlackLittermanPrior(; a_views = blview, f_views = blfview,
                                            sets = setsdf, l = 1, w = w), rddf)
    @test ag.mu[keep] == ao.mu
    # No weights is no reduction: the equilibrium mean takes equal weights over the reduced
    # axis, which is the hand-reduced fit's answer (#1912).
    fo0 = prior(FactorBlackLittermanPrior(; views = blfview, sets = setsdfk, l = 1), rddfk)
    fg0 = prior(FactorBlackLittermanPrior(; views = blfview, sets = setsdf, l = 1), rddf)
    @test fg0.mu[keep] == fo0.mu
    @test isnan(fg0.mu[k])
end

@testset "A value-level verb reduces a population and a weight path of weights (#1912)" begin
    # The weights are viewed at the mask by shape: a population member by member, a path by
    # columns. The oracle is the same verb on the hand-reduced prior and weights.
    rm = ConditionalValueatRisk()
    wv = [fill(0.2, 5), [0.25, 0.25, 0.0, 0.25, 0.25]]
    wvk = [fill(0.2, 4), fill(0.25, 4)]
    # A population holding the dead asset in one member is refused by name under `strict`,
    # and warns otherwise; the held weight is dropped, so the figure is the oracle's.
    err = try
        expected_risk(rm, wv, prn; strict = true)
        nothing
    catch e
        e
    end
    @test isa(err, ArgumentError)
    @test occursin("Assets [3] are not investable", err.msg)
    held = @test_logs (:warn,) expected_risk(rm, wv, prn)
    @test held ≈ [expected_risk(rm, wvk[1], prk), expected_risk(rm, wvk[2], prk)]
    # One weight vector reads the same rule.
    wd = [0.25, 0.25, 0.1, 0.2, 0.2]
    errd = try
        expected_risk(rm, wd, prn; strict = true)
        nothing
    catch e
        e
    end
    @test isa(errd, ArgumentError)
    @test occursin("Assets [3] are not investable", errd.msg)
    @test (@test_logs (:warn,) expected_risk(rm, wd, prn)) ≈
          expected_risk(rm, wd[keep], prk)
    # A member that holds nothing in the dead asset has nothing to refuse or to warn about.
    clean = @test_logs expected_risk(rm, wv[2:2], prn; strict = true)
    @test clean ≈ [expected_risk(rm, wvk[2], prk)]
    # The same holds for a weight path, whose rows are observations: the mask selects its
    # columns and every row keeps its observation.
    W = repeat(transpose(wv[1]), T)
    W[(T ÷ 2):end, :] .= transpose(wv[2])
    Wk = W[:, keep]
    @test_throws ArgumentError expected_risk(rm, W, prn; strict = true)
    @test (@test_logs (:warn,) expected_risk(rm, W, prn)) ≈ expected_risk(rm, Wk, prk)
    Wc = repeat(transpose(wv[2]), T)
    @test (@test_logs expected_risk(rm, Wc, prn; strict = true)) ≈
          expected_risk(rm, Wc[:, keep], prk)
end

@testset "A view row that resolves and cancels is still dropped, and is not a typo" begin
    # The empty-row path narrowed rather than disappeared. A name that does not resolve now
    # takes its row at the name, so the only way left to reach this branch is a row whose
    # names all resolve and whose coefficients annihilate it -- `A - A`, which
    # `parse_equation` folds to a single term with coefficient zero.
    bsets = UniverseSets(; xkey = "nx", dict = Dict("nx" => ["A", "B", "C"]))
    blv = PortfolioOptimisers.get_black_litterman_views(parse_equation(["A - A == 0.0",
                                                                        "B == 0.01"]),
                                                        bsets)
    @test size(blv.P) == (1, 3)
    @test blv.Q == [0.01]
    # It joins `excl`, so a per-view confidence vector keeps its alignment.
    @test blv.excl == [1]
    @test collect(PortfolioOptimisers.remove_excl_views([0.1, 0.2], blv.excl)) == [0.2]
    # And `strict` still refuses it, because nothing about it is a departure.
    @test_throws IsZeroError PortfolioOptimisers.get_black_litterman_views(parse_equation("A - A == 0.0"),
                                                                           bsets;
                                                                           strict = true)
    # `A` is in the universe, so the refusal must not say the row matched nothing: it says
    # the row resolved and cancelled, which is the failure the user has to fix (#943).
    msg = try
        PortfolioOptimisers.get_black_litterman_views(parse_equation("A - A == 0.0"), bsets;
                                                      strict = true)
    catch e
        sprint(showerror, e)
    end
    @test occursin("view `", msg)
    @test occursin("resolved every name against the universe (3 assets under key `nx`)",
                   msg)
    @test occursin("still summed to zero, so it constrains nothing", msg)
    @test !occursin("dropped", msg)
    @test !occursin("matched no", msg)
end

@testset "A result-taking consumer pairs the three the result carries on two universes (#884)" begin
    PO = PortfolioOptimisers
    # A result carries `w` on the caller's universe, and `pr` and `fees` on the one the fit
    # solved. `result_investable_view` is the one place the three are paired, and every
    # result-taking arity reads through it. The oracle is the hand-reduced problem, scored
    # by the bare-array verbs over the four live assets.
    fees = Fees(; l = fill(0.001, N), s = fill(0.002, N))
    feesk = Fees(; l = fill(0.001, length(keep)), s = fill(0.002, length(keep)))
    res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = prn, slv = slv, fees = fees)), rd)
    imsk = BitVector([1, 1, 0, 1, 1])
    @test PO.result_investable_mask(res) == imsk
    @test res.fees.imsk == imsk
    wk = res.w[keep]
    cvar = ConditionalValueatRisk()

    @testset "The verb answers on the investable universe" begin
        m, w, prv, fv, nxv = PO.result_investable_view(res, nothing, nothing, nx)
        @test m == imsk
        @test collect(w) == wk
        @test prv === res.pr
        @test fv === res.fees
        @test collect(nxv) == nx[keep]
        # A caller's carrier is on the caller's universe, and is viewed at the mask: a
        # prior and a returns result through their own `port_opt_view`, a matrix by its
        # columns.
        _, _, prc, _, _ = PO.result_investable_view(res, prn)
        @test collect(prc.mu) == prk.mu
        @test size(prc.X) == (T, length(keep))
        _, _, rdc, _, _ = PO.result_investable_view(res, rd)
        @test collect(rdc.nx) == nx[keep]
        @test size(rdc.X) == (T, length(keep))
        _, _, Xc, _, _ = PO.result_investable_view(res, X)
        @test Xc == X[:, keep]
        # The result's own prior handed back is taken as it is, by identity.
        _, _, own, _, _ = PO.result_investable_view(res, res.pr)
        @test own === res.pr
        # A caller's fee takes the door a fee takes at the fit, with the mask's own width,
        # and comes back marked; the result's own is taken as it is.
        _, _, _, fc, _ = PO.result_investable_view(res, nothing, fees)
        @test fc.imsk == imsk
        @test collect(fc.l) == feesk.l
        @test collect(fc.s) == feesk.s
        @test PO.investable_fees_view(fees, imsk, N).l ==
              PO.investable_fees_view(fees, imsk, X).l
        # A result that reduced on nothing returns the three unchanged.
        resf = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pr, slv = slv, fees = fees)),
                        rd)
        m0, w0, pr0, f0, nx0 = PO.result_investable_view(resf, nothing, nothing, nx)
        @test isnothing(m0)
        @test w0 === resf.w
        @test pr0 === resf.pr
        @test f0 === resf.fees
        @test nx0 === nx
        # A caller's carrier on a result with no mask is taken as it is, and a caller's fee
        # loses its carriers under the `nothing` mask, as it does at the fit's door.
        @test PO.result_investable_view(resf, prn)[3] === prn
        lqf = Fees(; l = fill(0.001, N), lq = Turnover(; w = fill(0.2, N), val = 0.01))
        @test isnothing(PO.result_investable_view(resf, nothing, lqf)[4].lq)
    end

    @testset "The two-axis split from a width is the split from a matrix" begin
        lqf = Fees(; l = fill(0.001, N), lq = Turnover(; w = fill(0.2, N), val = 0.01))
        m = BitVector(in(keep).(1:N))
        a = PO.investable_fees_view(lqf, m, N)
        b = PO.investable_fees_view(lqf, m, X)
        @test collect(a.l) == collect(b.l)
        @test collect(a.lq.w) == collect(b.lq.w) == [0.2]
        @test a.imsk == b.imsk == m
        # A full mask leaves no complement, so the carriers go.
        @test isnothing(PO.investable_fees_view(lqf, trues(N), N).lq)
    end

    @testset "expected_risk, calc_net_returns and performance_summary reach the oracle" begin
        oracle = expected_risk(cvar, wk, prk, feesk)
        @test expected_risk(cvar, res) ≈ oracle
        @test expected_risk(cvar, res, prn) ≈ oracle
        @test expected_risk(cvar, res, rd) ≈ oracle
        @test expected_risk(cvar, res, X) ≈ oracle
        @test expected_risk(cvar, res, res.pr) ≈ oracle
        @test expected_risk(cvar, res, prn, fees) ≈ oracle
        @test expected_risk(cvar, res, nothing, fees) ≈ oracle
        @test expected_risk(cvar, res, X, fees) ≈ oracle
        ret = calc_net_returns(wk, X[:, keep], feesk)
        @test calc_net_returns(res, res.pr) ≈ ret
        @test calc_net_returns(res, prn) ≈ ret
        @test calc_net_returns(res, rd) ≈ ret
        @test calc_net_returns(res, X) ≈ ret
        @test calc_net_returns(res, X, fees) ≈ ret
        @test performance_summary(res, rd).ann_return ≈
              performance_summary(wk, X[:, keep], feesk).ann_return
    end

    @testset "A caller's fee reduced on another mask is refused at the verb too" begin
        other = PO.investable_fees_view(fees, BitVector([0, 1, 1, 1, 1]), N)
        @test_throws ArgumentError PO.result_investable_view(res, nothing, other)
    end
end

@testset "A precomputed fallback result ends the chain as the answer" begin
    # The `fb` field of an estimator admits a precomputed result. `optimise` called
    # `optimise_once` on it and raised a MethodError, because no method solves a result.
    rd3 = ReturnsResult(; nx = ["A", "B", "C"], X = randn(StableRNG(3), 10, 3))
    pre = optimise(EqualWeighted(), rd3)
    slv0 = Solver(; name = :none, solver = nothing)
    mr = MeanRisk(; opt = JuMPOptimiser(; slv = slv0), fb = pre)
    res = optimise(mr, rd3)
    @test isa(res, NaiveOptimisationResult)
    @test isa(res.retcode, OptimisationSuccess)
    @test res.w == pre.w
    @test length(res.fb) == 1
    @test res.fb[1][1] === mr
    @test isa(res.fb[1][2].retcode, OptimisationFailure)
    # A failed precomputed result is still the answer: nothing follows it.
    failed = optimise(PreviousWeights(), rd3)
    res = optimise(MeanRisk(; opt = JuMPOptimiser(; slv = slv0), fb = failed), rd3)
    @test isa(res.retcode, OptimisationFailure)
    @test all(isnan, res.w)
    @test length(res.fb) == 1
    # Its own chain is replaced by the chain of this walk, and not walked.
    chained = PortfolioOptimisers.factory(failed, [(EqualWeighted(), pre)])
    res = optimise(MeanRisk(; opt = JuMPOptimiser(; slv = slv0), fb = chained), rd3)
    @test isa(res.retcode, OptimisationFailure)
    @test length(res.fb) == 1
    @test isa(res.fb[1][1], MeanRisk)
    # The result may sit behind an estimator fallback.
    res = optimise(PreviousWeights(; fb = pre), rd3)
    @test isa(res.retcode, OptimisationSuccess)
    @test res.w == pre.w
    # A result has no estimator to refit, so both meta-optimiser checks pass it.
    @test isnothing(PortfolioOptimisers.assert_internal_optimiser(pre))
    @test isnothing(PortfolioOptimisers.assert_external_optimiser(pre))
end

@testset "A solve whose prior prices no asset of a covered window fails, and its fallback runs (#2559)" begin
    # One row covers every asset, and its covariance has no finite entry, so the prior
    # prices no asset (#2551). The solve states no universe, as over a window that covers no
    # asset. Before #2559 each solve below raised the IsEmptyError of `investable_mask`.
    rd1 = ReturnsResult(; nx = nx, X = X[1:1, :])
    @test all(PortfolioOptimisers.optimiser_coverage_flags(rd1,
                                                           MeanRisk(;
                                                                    opt = JuMPOptimiser(;
                                                                                        slv = slv))))
    @testset "$(nameof(typeof(opt)))" for opt in
                                          (MeanRisk(; opt = JuMPOptimiser(; slv = slv)),
                                           InverseVolatility(), HierarchicalRiskParity())
        res = optimise(opt, rd1)
        @test isa(res.retcode, OptimisationFailure)
        @test occursin("prices no asset", res.retcode.res)
        @test all(isnan, res.w)
        @test length(res.w) == N
    end
    # The fallback answers.
    res = with_logger(NullLogger()) do
        optimise(MeanRisk(; opt = JuMPOptimiser(; slv = slv), fb = EqualWeighted()), rd1)
    end
    @test isa(res.retcode, OptimisationSuccess)
    @test res.w ≈ fill(inv(N), N)
    @test isa(res.fb[1][2].retcode, OptimisationFailure)
    # The solve over the carry reads the same estimate, and fails as the batch solve does.
    mr = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
    resc = optimise(PortfolioOptimisers.partial_fit!(PortfolioOptimisers.update_online_estimator(mr),
                                                     rd1))
    @test isa(resc.retcode, OptimisationFailure)
    # A direct call keeps the refusal.
    @test_throws PortfolioOptimisers.NoInvestableAssetError PortfolioOptimisers.investable_mask(prior(EmpiricalPrior(),
                                                                                                      rd1))
end

@testset "A composite prior over an inner prior in its warm-up prices no asset, and a solve falls back (#2587)" begin
    PO = PortfolioOptimisers
    # Ten rows cover every asset, and the exponentially weighted moments of the inner prior are
    # in their warm-up, so the inner prior prices no asset, as an `EmpiricalPrior` in its
    # warm-up does (#2551). Before #2587 every composite below raised
    # `ArgumentError: matrix contains Infs or NaNs` from the repair of the lifted covariance or
    # from the master equations of a Black-Litterman prior, so `optimise` raised and no
    # fallback ran. Since the ruling of option B, every composite gives the `NaN` estimate,
    # and only the consumer refuses it.
    rdw = ReturnsResult(; nx = nx, X = X[1:10, :], nf = nf, F = F[1:10, :])
    @test all(PO.optimiser_coverage_flags(rdw,
                                          MeanRisk(; opt = JuMPOptimiser(; slv = slv))))
    sw = UniverseSets(; dict = Dict("nx" => nx, "nf" => nf))
    wpe = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                         ce = RegimeAdjustedExpWeightedCovariance(;
                                                                  centring = PreCentred()))
    fpw = FactorPrior(; pe = wpe)
    fv = LinearConstraintEstimator(; val = "f1 == 0.001")
    av = LinearConstraintEstimator(; val = "a == 0.001")
    fbl = FactorBlackLittermanPrior(; pe = wpe, views = fv, sets = sw)
    hofp = HighOrderFactorPriorEstimator(; pe = fpw)
    bbl = BayesianBlackLittermanPrior(; pe = fpw, views = fv, sets = sw)
    epv = LinearConstraintEstimator(; val = "a >= 0.001")
    # Two views give the master equations a 2 x 2 system, which LAPACK refuses when it holds
    # `NaN`. A single view is a 1 x 1 system, which the solve divides without LAPACK.
    fv2 = LinearConstraintEstimator(; val = ["f1 == 0.001", "f2 == 0.002"])
    fbl2 = FactorBlackLittermanPrior(; pe = wpe, views = fv2, sets = sw)
    # The asset prior prices every asset, and the factor prior alone is in its warm-up.
    abl = AugmentedBlackLittermanPrior(; a_pe = EmpiricalPrior(), f_pe = wpe, a_views = av,
                                       f_views = fv, sets = sw)
    # Each batch estimator beside its online form. A prior that reads factor returns folds
    # through the sample buffer of `Online`, and a forwarding host folds its wrapped prior.
    lifts = (fpw => PO.Online(fpw), fbl => PO.Online(fbl), fbl2 => PO.Online(fbl2),
             HighOrderPriorEstimator(; pe = fpw) =>
                 HighOrderPriorEstimator(; pe = PO.Online(fpw)))
    # The asset prior is in its warm-up, and the factor prior prices every factor.
    abla = AugmentedBlackLittermanPrior(; a_pe = wpe, f_pe = EmpiricalPrior(), a_views = av,
                                        f_views = fv, sets = sw)
    reductions = (hofp => PO.Online(hofp), bbl => PO.Online(bbl), abl => PO.Online(abl),
                  abla => PO.Online(abla),
                  BlackLittermanPrior(; pe = fpw, views = av, sets = sw) =>
                      BlackLittermanPrior(; pe = PO.Online(fpw), views = av, sets = sw),
                  BlackLittermanPrior(; pe = wpe, views = av, sets = sw) =>
                      BlackLittermanPrior(; pe = PO.Online(wpe), views = av, sets = sw),
                  EntropyPoolingPrior(; pe = fpw, sets = sw, mu_views = epv) =>
                      PO.Online(EntropyPoolingPrior(; pe = fpw, sets = sw, mu_views = epv)),
                  MeucciEntropyPoolingPrior(; pe = wpe, sets = sw, mu_views = epv) =>
                      PO.Online(MeucciEntropyPoolingPrior(; pe = wpe, sets = sw,
                                                          mu_views = epv)),
                  # The single-stage solve of each entropy pooling prior has its own guard.
                  EntropyPoolingPrior(; pe = wpe, sets = sw, mu_views = epv,
                                      stages = H0_EntropyPooling()) =>
                      PO.Online(EntropyPoolingPrior(; pe = wpe, sets = sw, mu_views = epv,
                                                    stages = H0_EntropyPooling())),
                  MeucciEntropyPoolingPrior(; pe = wpe, sets = sw, mu_views = epv,
                                            stages = H0_EntropyPooling()) =>
                      PO.Online(MeucciEntropyPoolingPrior(; pe = wpe, sets = sw,
                                                          mu_views = epv,
                                                          stages = H0_EntropyPooling())),
                  # A prior that reads the regression of a wrapped prior meets a `NaN`
                  # estimate with no regression, so it checks the estimate first.
                  HighOrderFactorPriorEstimator(; pe = abl) =>
                      PO.Online(HighOrderFactorPriorEstimator(; pe = abl)),
                  BayesianBlackLittermanPrior(; pe = abla, views = fv, sets = sw) =>
                      PO.Online(BayesianBlackLittermanPrior(; pe = abla, views = fv,
                                                            sets = sw)))
    online_prior(oe) = prior(PO.partial_fit!(PO.update_online_estimator(oe), rdw))
    # A prior that lifts the factor moments carries their `NaN`: the estimate is `NaN` at
    # every entry of the covariance, in batch and online.
    @testset "$(nameof(typeof(pe)))" for (pe, oe) in lifts
        pr = with_logger(NullLogger()) do
            return prior(pe, rdw)
        end
        @test all(isnan, pr.sigma)
        @test all(isnan, pr.mu)
        pro = with_logger(NullLogger()) do
            return online_prior(oe)
        end
        @test isequal(pro.mu, pr.mu)
        @test isequal(pro.sigma, pr.sigma)
    end
    # A prior that reduces to the Investable Mask of its inner prior gives the `NaN`
    # estimate, in batch and online, and the two agree.
    @testset "$(nameof(typeof(pe)))" for (pe, oe) in reductions
        pr = with_logger(NullLogger()) do
            return prior(pe, rdw)
        end
        @test PO.prices_no_asset(pr)
        @test_throws PO.NoInvestableAssetError PO.investable_mask(pr)
        pro = with_logger(NullLogger()) do
            return online_prior(oe)
        end
        @test isequal(pro.mu, pr.mu)
        @test isequal(pro.sigma, pr.sigma)
    end
    # Over each, the solve fails, and the fallback answers. The solve over the fold fails as
    # the batch solve does.
    @testset "The solve over $(nameof(typeof(pe)))" for (pe, oe) in
                                                        (lifts..., reductions...)
        res = with_logger(NullLogger()) do
            return optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv)), rdw)
        end
        @test isa(res.retcode, OptimisationFailure)
        @test occursin("no asset of the prior result is investable", res.retcode.res)
        @test all(isnan, res.w)
        resf = with_logger(NullLogger()) do
            return optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                     fb = EqualWeighted()), rdw)
        end
        @test isa(resf.retcode, OptimisationSuccess)
        @test resf.w ≈ fill(inv(N), N)
        mro = MeanRisk(; opt = JuMPOptimiser(; pe = oe, slv = slv))
        reso = with_logger(NullLogger()) do
            return optimise(PO.partial_fit!(PO.update_online_estimator(mro), rdw))
        end
        @test isa(reso.retcode, OptimisationFailure)
        @test all(isnan, reso.w)
    end
end

# A prior that refuses a window whose assets it cannot price, as a prior that a user writes can.
struct RefusingPrior <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset end
function PortfolioOptimisers.prior(::RefusingPrior)
    return throw(PortfolioOptimisers.NoInvestableAssetError("no asset"))
end
@testset "Every prior gives the `NaN` estimate over a window that it covers, so a consumer falls back or answers (#2587)" begin
    PO = PortfolioOptimisers
    # The cells where a raise of a prior and the `NaN` estimate differ. A prior that raised
    # stopped a `Pipeline`, whose prior step runs outside a solve, and a whole opinion pool,
    # whose other opinion prices every asset.
    rdw = ReturnsResult(; nx = nx, X = X[1:10, :], nf = nf, F = F[1:10, :])
    sw = UniverseSets(; dict = Dict("nx" => nx, "nf" => nf))
    wpe = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                         ce = RegimeAdjustedExpWeightedCovariance(;
                                                                  centring = PreCentred()))
    av = LinearConstraintEstimator(; val = "a == 0.001")
    epv = LinearConstraintEstimator(; val = "a >= 0.001")
    bl = BlackLittermanPrior(; pe = wpe, views = av, sets = sw)
    mrf = MeanRisk(; opt = JuMPOptimiser(; slv = slv), fb = EqualWeighted())
    @testset "A Pipeline whose prior step reduces falls back" begin
        pl = Pipeline(; steps = (bl, mrf))
        res = with_logger(NullLogger()) do
            return fit(pl, rdw)
        end
        @test res.w ≈ fill(inv(N), N)
        # The first fold of the walk-forward is in the warm-up, and the last fold prices
        # every asset.
        cv = IndexWalkForward(10, 20; expand_train = true)
        p = with_logger(NullLogger()) do
            return cross_val_predict(pl, rd, cv)
        end
        @test length(p.pred) == 9
        @test isa(p.pred[1].res.retcode, OptimisationSuccess)
        @test p.pred[1].res.w ≈ fill(inv(N), N)
        @test isa(p.pred[1].res.fb[1][2].retcode, OptimisationFailure)
        @test isnothing(p.pred[end].res.fb)
        @test all(isfinite, p.pred[end].res.w)
        # The fold equals the solve over the same rows with no Pipeline.
        pm = with_logger(NullLogger()) do
            return cross_val_predict(MeanRisk(; opt = JuMPOptimiser(; pe = bl, slv = slv),
                                              fb = EqualWeighted()), rd, cv)
        end
        @test all(i -> isapprox(p.pred[i].res.w, pm.pred[i].res.w; rtol = 1e-6),
                  eachindex(p.pred))
    end
    @testset "An opinion pool with one opinion in its warm-up answers" begin
        opp = OpinionPoolingPrior(;
                                  pes = [EntropyPoolingPrior(; pe = wpe, sets = sw,
                                                             mu_views = epv),
                                         EntropyPoolingPrior(; sets = sw, mu_views = epv)],
                                  pe = EmpiricalPrior())
        pr = with_logger(NullLogger()) do
            return prior(opp, rdw)
        end
        @test isnothing(PO.investable_mask(pr))
        res = with_logger(NullLogger()) do
            return optimise(MeanRisk(; opt = JuMPOptimiser(; pe = opp, slv = slv)), rdw)
        end
        @test isa(res.retcode, OptimisationSuccess)
        @test all(isfinite, res.w)
        # With every opinion in its warm-up, the pool prices no asset, and the solve falls
        # back.
        opn = OpinionPoolingPrior(;
                                  pes = [EntropyPoolingPrior(; pe = wpe, sets = sw,
                                                             mu_views = epv)], pe = wpe)
        prn = with_logger(NullLogger()) do
            return prior(opn, rdw)
        end
        @test PO.prices_no_asset(prn)
        resn = with_logger(NullLogger()) do
            return optimise(MeanRisk(; opt = JuMPOptimiser(; pe = opn, slv = slv),
                                     fb = EqualWeighted()), rdw)
        end
        @test resn.w ≈ fill(inv(N), N)
        @test isa(resn.fb[1][2].retcode, OptimisationFailure)
    end
    @testset "A user prior that refuses its window still falls back in the read of a fold" begin
        # A prior of the library gives the `NaN` estimate, and a prior that a user writes
        # can still refuse such a window. The read of the fold then states the prior that
        # prices no asset, so the solve fails as the batch solve does.
        pz = PO.read_folded_prior(RefusingPrior(), rdw)
        @test isa(pz, LowOrderPrior)
        @test PO.prices_no_asset(pz)
        @test size(pz.sigma) == (N, N)
        @test pz.X === rdw.X
    end
end
# A composite prior that a user writes. It fits an inner prior and reads the spectrum of its
# covariance, which LAPACK refuses when it holds `NaN`, as the factorisation of a posterior of
# the library does. Its only check is the one of `@return_no_asset_estimate`.
struct DoublingCompositePrior{P} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    pe::P
end
function doubling_posterior(::DoublingCompositePrior,
                            inner::PortfolioOptimisers.AbstractPriorResult)
    eigvals(Symmetric(inner.sigma))
    return PortfolioOptimisers.forward_prior(inner; sigma = 2 .* inner.sigma,
                                             chol = nothing)
end
function PortfolioOptimisers.prior(pe::DoublingCompositePrior,
                                   X::PortfolioOptimisers.MatNum,
                                   F::Union{Nothing, PortfolioOptimisers.MatNum} = nothing,
                                   pnl = nothing; dims::Int = 1, kwargs...)
    inner = prior(pe.pe, X, F, pnl; dims = dims, kwargs...)
    PortfolioOptimisers.@return_no_asset_estimate(inner)
    return doubling_posterior(pe, inner)
end
# Two bare callers of the macro: one with the default estimate, and one with a given estimate
# that counts its own evaluations.
function no_asset_or_step(inner::PortfolioOptimisers.AbstractPriorResult)
    PortfolioOptimisers.@return_no_asset_estimate(inner)
    return :step
end
function counted_no_asset_or_step(inner::PortfolioOptimisers.AbstractPriorResult,
                                  count::Base.RefValue{Int})
    PortfolioOptimisers.@return_no_asset_estimate(inner, (count[] += 1; :estimate))
    return :step
end
@testset "A composite prior gives the `NaN` estimate through the one check of `@return_no_asset_estimate` (#2596)" begin
    PO = PortfolioOptimisers
    rdw = ReturnsResult(; nx = nx, X = X[1:10, :], nf = nf, F = F[1:10, :])
    wpe = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                         ce = RegimeAdjustedExpWeightedCovariance(;
                                                                  centring = PreCentred()))
    cp = DoublingCompositePrior(wpe)
    quiet(f) = with_logger(f, NullLogger())
    inner = quiet(() -> prior(wpe, rdw))
    @test PO.prices_no_asset(inner)
    # The step of the new prior raises over the inner result of the warm-up.
    @test_throws ArgumentError doubling_posterior(cp, inner)
    # The prior gives the `NaN` estimate of its inner prior, the default of the macro, and
    # does not run its step.
    prw = quiet(() -> prior(cp, rdw))
    @test PO.prices_no_asset(prw)
    @test isequal(prw.mu, inner.mu)
    @test isequal(prw.sigma, inner.sigma)
    @test prw.X === inner.X
    @test isnothing(prw.chol)
    @test_throws PO.NoInvestableAssetError PO.investable_mask(prw)
    # Over a window that the inner prior prices, the step runs.
    prf = prior(cp, rd)
    @test prf.sigma == 2 .* prior(wpe, rd).sigma
    # A solve over the warm-up fails, and its fallback answers.
    res = quiet(() -> optimise(MeanRisk(; opt = JuMPOptimiser(; pe = cp, slv = slv),
                                        fb = EqualWeighted()), rdw))
    @test res.w ≈ fill(inv(N), N)
    @test isa(res.fb[1][2].retcode, OptimisationFailure)
    # The default estimate is a new result that drops the Cholesky factor of the inner
    # result, which no longer factors its `NaN` covariance.
    innerc = PO.forward_prior(inner; chol = Matrix(1.0I, N, N))
    prc = no_asset_or_step(innerc)
    @test prc !== innerc
    @test isnothing(prc.chol)
    @test isequal(prc.mu, innerc.mu)
    @test isequal(prc.sigma, innerc.sigma)
    @test no_asset_or_step(prior(wpe, rd)) === :step
    # A given estimate runs once when the inner result prices no asset, and not otherwise.
    count = Ref(0)
    @test counted_no_asset_or_step(inner, count) === :estimate
    @test counted_no_asset_or_step(prior(wpe, rd), count) === :step
    @test count[] == 1
    # The check and the default estimate each read `inner`, so an expression in its place
    # would run twice. The macro takes the name of a local alone.
    # `@macroexpand` resolves the module at expansion, so it names the global module.
    @test_throws ArgumentError @macroexpand PortfolioOptimisers.@return_no_asset_estimate(prior(cp))
end
# A factor prior that a user writes, whose covariance is indefinite, as that of a
# `DistanceCovariance` on a short window can be.
struct IndefiniteFactorPrior <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset end
function PortfolioOptimisers.prior(::IndefiniteFactorPrior, X::PortfolioOptimisers.MatNum,
                                   F::Union{Nothing, PortfolioOptimisers.MatNum} = nothing,
                                   pnl = nothing; kwargs...)
    sigma = fill(-0.65e-4, size(X, 2), size(X, 2))
    sigma[diagind(sigma)] .= 1e-4
    return PortfolioOptimisers.forward_prior(prior(EmpiricalPrior(), X); sigma = sigma,
                                             chol = nothing)
end
@testset "A composite prior over a `FactorPrior` whose factor covariance has no square root gives the `NaN` estimate (#2596, #2739)" begin
    PO = PortfolioOptimisers
    # The lift of the inner prior finds no square root, so the inner prior gives the `NaN`
    # estimate in its own step. The check of each composite over it reads that estimate.
    sw = UniverseSets(; dict = Dict("nx" => nx, "nf" => nf))
    fp = FactorPrior(; pe = IndefiniteFactorPrior())
    av = LinearConstraintEstimator(; val = "a == 0.001")
    fv = LinearConstraintEstimator(; val = "f1 == 0.001")
    epv = LinearConstraintEstimator(; val = "a >= 0.001")
    quiet(f) = with_logger(f, NullLogger())
    inner = @test_logs (:warn, r"matrix has no square root") match_mode = :any prior(fp, rd)
    @test PO.prices_no_asset(inner)
    composites = (BlackLittermanPrior(; pe = fp, views = av, sets = sw),
                  BayesianBlackLittermanPrior(; pe = fp, views = fv, sets = sw),
                  EntropyPoolingPrior(; pe = fp, sets = sw, mu_views = epv),
                  MeucciEntropyPoolingPrior(; pe = fp, sets = sw, mu_views = epv),
                  HighOrderFactorPriorEstimator(; pe = fp))
    @testset "$(nameof(typeof(pe)))" for pe in composites
        prc = quiet(() -> prior(pe, rd))
        @test PO.prices_no_asset(prc)
        @test isequal(prc.mu, inner.mu)
        @test isequal(prc.sigma, inner.sigma)
        res = quiet(() -> optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                            fb = EqualWeighted()), rd))
        @test res.w ≈ fill(inv(N), N)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
    end
end
@testset "A factor family over a window of one row gives the `NaN` estimate, so a solve falls back (#2597)" begin
    PO = PortfolioOptimisers
    # A regression with an intercept has no fit over one row, and a covariance over one row
    # is `NaN`. So the factor prior prices no factor, and the factor family gives the `NaN`
    # estimate before it fits a regression. The previous release raised the `ArgumentError`
    # of the regression from `optimise`, and no fallback ran.
    rd1 = ReturnsResult(; nx = nx, X = X[1:1, :], nf = nf, F = F[1:1, :])
    sw = UniverseSets(; dict = Dict("nx" => nx, "nf" => nf))
    fv = LinearConstraintEstimator(; val = ["f1 == 0.001", "f2 == 0.002"])
    epv = LinearConstraintEstimator(; val = "a >= 0.001")
    fp = FactorPrior()
    priors = (fp, FactorBlackLittermanPrior(; views = fv, sets = sw),
              BayesianBlackLittermanPrior(; pe = fp, views = fv, sets = sw),
              EntropyPoolingPrior(; pe = fp, sets = sw, mu_views = epv),
              HighOrderFactorPriorEstimator(; pe = fp))
    @testset "$(nameof(typeof(pe)))" for pe in priors
        pr = prior(pe, rd1)
        @test PO.prices_no_asset(pr)
        @test_throws PO.NoInvestableAssetError PO.investable_mask(pr)
    end
    # The `NaN` estimate holds the returns and no factor block.
    pr1 = prior(fp, rd1)
    @test pr1.X == rd1.X
    @test isnothing(pr1.rr)
    @test isnothing(pr1.f_pr)
    # The covariance of the `NaN` estimate is about its own `mu`, because it holds no factor
    # block to lift a location from. The location read raised a `MethodError` before.
    @test isequal(PO.forecast_location(fp, rd1), pr1.mu)
    # A consumer that reads the factor block refuses the `NaN` estimate with the error of
    # `investable_mask`, and a message that names the window. It gave the `IsNothingError`
    # that tells the caller to use a factor prior, which the caller does (#2603).
    err = try
        PO.assert_prior_regression(pr1, :pr)
    catch e
        e
    end
    @test isa(err, PO.NoInvestableAssetError)
    @test occursin("`pr` is the `NaN` estimate", err.msg)
    @test_throws PO.NoInvestableAssetError PO.attribution_prior_block(pr1)
    @test_throws PO.NoInvestableAssetError PO.asset_panel(RegressionPanel(), pr1, rd1,
                                                          nothing)
    # A prior that prices an asset and fits no regression keeps the `IsNothingError`.
    @test_throws PO.IsNothingError PO.assert_prior_regression(prior(EmpiricalPrior(), rd))
    # The fit from a state over the same row gives the batch answer.
    pro = prior(PO.partial_fit!(PO.update_online_estimator(PO.Online(fp)), rd1))
    @test isequal(pro.mu, pr1.mu)
    @test isequal(pro.sigma, pr1.sigma)
    # A direct call of the regression still refuses one row by name.
    @test_throws ArgumentError regression(StepwiseRegression(), rd1)
    opts = (MeanRisk(; opt = JuMPOptimiser(; pe = fp, slv = slv), fb = EqualWeighted()),
            InverseVolatility(; pe = fp, fb = EqualWeighted()),
            SubsetResampling(; subset_size = 0.8, rng = StableRNG(100), seed = 42, pe = fp,
                             opt = MeanRisk(; opt = JuMPOptimiser(; slv = slv)),
                             fb = EqualWeighted()))
    @testset "The solve of $(nameof(typeof(opt)))" for opt in opts
        res = optimise(opt, rd1)
        @test isa(res.retcode, OptimisationSuccess)
        @test !isnothing(res.fb)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        @test res.w ≈ fill(1 / N, N)
    end
end
# A factor prior that a user writes, which states no moment for the factors in `k`.
struct PartialFactorPrior <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    k::Vector{Int}
end
function PortfolioOptimisers.prior(pe::PartialFactorPrior, X::PortfolioOptimisers.MatNum,
                                   ::Union{Nothing, PortfolioOptimisers.MatNum} = nothing,
                                   pnl = nothing; dims::Int = 1, kwargs...)
    pr = prior(EmpiricalPrior(), X; dims = dims)
    mu = copy(pr.mu)
    sigma = copy(pr.sigma)
    mu[pe.k] .= NaN
    sigma[pe.k, :] .= NaN
    sigma[:, pe.k] .= NaN
    return LowOrderPrior(; X = pr.X, mu = mu, sigma = sigma)
end
@testset "A factor prior with no moment for some factors determines the assets that load on the others alone (#2598)" begin
    PO = PortfolioOptimisers
    # Assets a and b load on f1, c on f2, and d and e on f3. The stepwise regression also
    # gives b a small loading on f2, so a factor prior with no moment for f2 determines the
    # moments of a, d and e alone. Before #2598 every factor family raised the LAPACK
    # `ArgumentError: matrix contains Infs or NaNs`, from `prior` and from `optimise` with
    # a fallback, because `0 * NaN` made the lift `NaN` at every asset.
    Bl = [1.0 0 0; 0.8 0 0; 0 1.0 0; 0 0 1.0; 0 0 0.7]
    Xl = F * transpose(Bl) .+ randn(StableRNG(42), T, N) ./ 400 .+ 0.0005
    rdl = ReturnsResult(; nx = nx, X = Xl, nf = nf, F = F)
    sw = UniverseSets(; dict = Dict("nx" => nx, "nf" => nf))
    d = [1, 4, 5]
    nfp = PartialFactorPrior([2])
    fp = FactorPrior(; pe = nfp)
    fv = LinearConstraintEstimator(; val = ["f1 == 0.001", "f3 == 0.002"])
    av = LinearConstraintEstimator(; val = ["a == 0.001", "b == 0.002"])
    quiet(f) = with_logger(f, NullLogger())
    # Each family beside the same family over the factor prior that states every moment.
    # The determined assets load on f2 with a zero loading, and a view on f1 and f3
    # updates the block of f1 and f3 alone, so the two agree on the determined block.
    pairs = (fp => FactorPrior(),
             FactorPrior(; pe = nfp, rsd = false) => FactorPrior(; rsd = false),
             FactorBlackLittermanPrior(; pe = nfp, views = fv, sets = sw) =>
                 FactorBlackLittermanPrior(; views = fv, sets = sw),
             BayesianBlackLittermanPrior(; pe = fp, views = fv, sets = sw) =>
                 BayesianBlackLittermanPrior(; pe = FactorPrior(), views = fv, sets = sw))
    @testset "$(nameof(typeof(pe)))" for (pe, pf) in pairs
        pr = quiet(() -> prior(pe, rdl))
        pfr = quiet(() -> prior(pf, rdl))
        @test findall(isnan, pr.mu) == [2, 3]
        @test findall(isnan, diag(pr.sigma)) == [2, 3]
        @test pr.mu[d] ≈ pfr.mu[d] atol = 1e-15
        @test pr.sigma[d, d] ≈ pfr.sigma[d, d] atol = 1e-15
        # The factor block states no moment for f2, and the moments of the others.
        @test findall(isnan, pr.f_pr.mu) == [2]
        @test pr.f_pr.mu[[1, 3]] ≈ pfr.f_pr.mu[[1, 3]] atol = 1e-15
    end
    # The joint system of the augmented prior holds the determined assets and the ready
    # factors, so it equals the same prior over those assets and factors alone. The view on
    # b, which the factor moments do not determine, is dropped.
    abl = AugmentedBlackLittermanPrior(; f_pe = nfp, a_views = av, f_views = fv, sets = sw)
    rdd = ReturnsResult(; nx = nx[d], X = Xl[:, d], nf = nf[[1, 3]], F = F[:, [1, 3]])
    abld = AugmentedBlackLittermanPrior(;
                                        a_views = LinearConstraintEstimator(;
                                                                            val = "a == 0.001"),
                                        f_views = fv,
                                        sets = UniverseSets(;
                                                            dict = Dict("nx" => nx[d],
                                                                        "nf" => nf[[1, 3]])))
    pra = quiet(() -> prior(abl, rdl))
    prd = quiet(() -> prior(abld, rdd))
    @test findall(isnan, pra.mu) == [2, 3]
    @test pra.mu[d] ≈ prd.mu atol = 1e-15
    @test pra.sigma[d, d] ≈ prd.sigma atol = 1e-15
    @test isequal(pra.f_pr.mu[[1, 3]], prd.f_pr.mu)
    @test isnan(pra.f_pr.mu[2])
    # A view on a factor with no moment has no prior to update, so the fit drops it with a
    # warning, and the result is the one without that view.
    bl_factor_logs(f) = begin
        res = nothing
        logs, _ = Test.collect_test_logs() do
            return res = f()
        end
        return res,
               filter(l -> occursin("for factors with no moment", string(l.message)), logs)
    end
    fv2 = LinearConstraintEstimator(; val = ["f2 == 0.001", "f3 == 0.002"])
    f3v = LinearConstraintEstimator(; val = "f3 == 0.002")
    for (pe2, pe3) in ((FactorBlackLittermanPrior(; pe = nfp, views = fv2, sets = sw),
                        FactorBlackLittermanPrior(; pe = nfp, views = f3v, sets = sw)),
                       (BayesianBlackLittermanPrior(; pe = fp, views = fv2, sets = sw),
                        BayesianBlackLittermanPrior(; pe = fp, views = f3v, sets = sw)),
                       (AugmentedBlackLittermanPrior(; f_pe = nfp, a_views = av, f_views = fv2, sets = sw),
                        AugmentedBlackLittermanPrior(; f_pe = nfp, a_views = av, f_views = f3v, sets = sw)))
        # One report for the fit, at `@info`, because a view is left. It names the factor
        # by its name on the factor axis, and not by its position (#2620).
        pr2, logs = bl_factor_logs(() -> prior(pe2, rdl))
        @test length(logs) == 1
        @test logs[1].level == Logging.Info
        @test occursin("`f2`", string(logs[1].message))
        @test !occursin("[2]", string(logs[1].message))
        @test !occursin("`f3`", string(logs[1].message))
        pr3 = quiet(() -> prior(pe3, rdl))
        @test isequal(pr2.mu, pr3.mu)
        @test isequal(pr2.sigma, pr3.sigma)
    end
    # The last view goes: the fit reports once, at `@warn`, and the result is the one that no
    # view gives. A view row that reads two factors with no moment names both.
    f2v = LinearConstraintEstimator(; val = "f2 == 0.001")
    for pe2 in (FactorBlackLittermanPrior(; pe = nfp, views = f2v, sets = sw),
                BayesianBlackLittermanPrior(; pe = fp, views = f2v, sets = sw),
                AugmentedBlackLittermanPrior(; f_pe = nfp,
                                             a_views = LinearConstraintEstimator(; val = "zz == 0.1"),
                                             f_views = f2v, sets = sw))
        pr2, logs = bl_factor_logs(() -> prior(pe2, rdl))
        @test length(logs) == 1
        @test logs[1].level == Logging.Warn
        @test occursin("`f2`", string(logs[1].message))
        @test occursin("no view at all", string(logs[1].message))
    end
    # No asset departs when no asset loads on f2, so the report is the one of the factor drop
    # alone, at the level of the asset rule, in the batch fold and in the online fold.
    Bn = [1.0 0 0; 0.8 0 0; 0 0 1.0; 0 0 1.0; 0 0 0.7]
    rdn = ReturnsResult(; nx = nx,
                        X = F * transpose(Bn) .+ randn(StableRNG(7), T, N) ./ 400, nf = nf,
                        F = F)
    for (vs, lvl) in ((fv2, Logging.Info), (f2v, Logging.Warn))
        for pe2 in (FactorBlackLittermanPrior(; pe = nfp, views = vs, sets = sw),
                    BayesianBlackLittermanPrior(; pe = fp, views = vs, sets = sw))
            _, logs = bl_factor_logs(() -> prior(pe2, rdn))
            if length(logs) == 1 # the regression must leave f2 unread by every asset
                @test logs[1].level == lvl
                @test occursin("`f2`", string(logs[1].message))
                @test !occursin("left the investable universe", string(logs[1].message))
                _, logs = bl_factor_logs(() -> prior(PO.partial_fit!(PO.update_online_estimator(PO.Online(pe2)),
                                                                     rdn)))
                @test length(logs) == 1
                @test logs[1].level == lvl
            else
                @test_broken false
            end
        end
    end
    # The report gives each cause a sentence of its own. A departed asset did not drop the
    # row of a factor with no moment, so that row does not stand under "Dropped over them".
    # Assets b and c depart in each fit over `rdl`.
    bv = LinearConstraintEstimator(; val = "b == 0.002")
    dep = "2 asset(s) left the investable universe and are excluded from this Black-Litterman fit: [\"b\", \"c\"]."
    asen = "Dropped over them: the view row `b == 0.002`."
    fsen = "Dropped for factors with no moment: the view row 1, which reads the factor(s) `f2`."
    cases = (
             # An asset departs and a factor drops a row, with a view left and with none.
             (AugmentedBlackLittermanPrior(; f_pe = nfp, a_views = av, f_views = fv2,
                                           sets = sw), Logging.Info, "$asen $fsen"),
             (AugmentedBlackLittermanPrior(; f_pe = nfp, a_views = bv, f_views = f2v,
                                           sets = sw), Logging.Warn, "$asen $fsen"),
             # The views are on the factor axis, so only the factor drops a row.
             (FactorBlackLittermanPrior(; pe = nfp, views = fv2, sets = sw), Logging.Info,
              fsen),
             (FactorBlackLittermanPrior(; pe = nfp, views = f2v, sets = sw), Logging.Warn,
              fsen),
             (BayesianBlackLittermanPrior(; pe = fp, views = fv2, sets = sw), Logging.Info,
              fsen),
             (BayesianBlackLittermanPrior(; pe = fp, views = f2v, sets = sw), Logging.Warn,
              fsen),
             # Only the departure drops a row: the report is the one before the factor list.
             (AugmentedBlackLittermanPrior(; f_pe = nfp, a_views = av, f_views = fv,
                                           sets = sw), Logging.Info, asen),
             (BlackLittermanPrior(; pe = fp, views = bv, sets = sw), Logging.Warn, asen))
    @testset "$(nameof(typeof(pe2))), $(lvl)" for (pe2, lvl, tail) in cases
        logs, _ = Test.collect_test_logs() do
            return prior(pe2, rdl)
        end
        @test length(logs) == 1
        @test logs[1].level == lvl
        msg = string(logs[1].message)
        @test startswith(msg, dep)
        @test endswith(msg, tail)
        @test count("Dropped over them", msg) == count("Dropped over them", tail)
        @test count("`f2`", msg) == count("`f2`", tail)
    end
    # The announce, on its own: no asset departed and the list holds a factor drop.
    for (viewless, lvl) in ((false, Logging.Info), (true, Logging.Warn))
        logs, _ = Test.collect_test_logs() do
            return PO.announce_bl_departures(String[], String[],
                                             ["the view row 1, which reads the factor(s) `f2`"],
                                             viewless)
        end
        @test length(logs) == 1
        @test logs[1].level == lvl
        @test occursin("for factors with no moment: the view row 1, which reads the factor(s) `f2`.",
                       string(logs[1].message))
        # A fit with no view left runs no update, so its report does not state one.
        @test occursin("The update runs over the other factors alone.",
                       string(logs[1].message)) == !viewless
    end
    logs, _ = Test.collect_test_logs() do
        return PO.announce_bl_departures(String[], String[], String[], false)
    end
    @test isempty(logs)
    # No drop emptied a fit with no view, so the report of the departure stays at `@info`,
    # and a warning of its own states the fit with no view.
    logs, _ = Test.collect_test_logs() do
        return PO.announce_bl_departures(["b"], String[], String[], true)
    end
    @test [l.level for l in logs] == [Logging.Info, Logging.Warn]
    @test occursin("No Black-Litterman view resolved", string(logs[2].message))
    # The list takes the drop at the site, and a fit with no factor to drop writes nothing.
    fdrops = String[]
    rdy = BitVector([true, false, true])
    blp = PO.bl_ready_preroll(fv2, sw, 0.5, Matrix(1.0I, 3, 3), nothing, 100, Float64,
                              false, rdy; fdrops = fdrops)
    @test size(blp.P) == (1, 2)
    @test fdrops == ["the view row 1, which reads the factor(s) `f2`"]
    empty!(fdrops)
    PO.bl_ready_preroll(fv, sw, 0.5, Matrix(1.0I, 3, 3), nothing, 100, Float64, false,
                        trues(3); fdrops = fdrops)
    @test isempty(fdrops)
    # A precomputed view with no `sets` numbers the factors.
    fdrops = String[]
    PO.bl_ready_preroll(BlackLittermanViews(; P = [0.0 1.0 0.0], Q = [0.001]), nothing, 0.5,
                        Matrix(1.0I, 3, 3), nothing, 100, Float64, false, rdy;
                        fdrops = fdrops)
    @test occursin("factor(s) `2`", fdrops[1])
    # A dense regression loads every asset on f2, so no asset is determined, and the prior
    # gives the `NaN` estimate.
    pdr = quiet(() -> prior(FactorPrior(; pe = nfp, re = DimensionReductionRegression()),
                            rdl))
    @test PO.prices_no_asset(pdr)
    # A prior over a factor family reads the determined assets as the investable ones.
    others = (HighOrderPriorEstimator(; pe = fp), HighOrderFactorPriorEstimator(; pe = fp),
              BlackLittermanPrior(; pe = fp, views = av, sets = sw),
              EntropyPoolingPrior(; pe = fp, sets = sw,
                                  mu_views = LinearConstraintEstimator(;
                                                                       val = "a >= 0.001")))
    @testset "$(nameof(typeof(pe)))" for pe in others
        pr = quiet(() -> prior(pe, rdl))
        @test findall(isnan, pr.mu) == [2, 3]
        @test all(isfinite, pr.sigma[d, d])
    end
    # A solve over each reads the determined assets, and over the dense regression it falls
    # back.
    @testset "The solve over $(nameof(typeof(pe)))" for pe in
                                                        (first.(pairs)..., abl, others...)
        res = quiet(() -> optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                            fb = EqualWeighted()), rdl))
        @test isa(res.retcode, OptimisationSuccess)
        @test isnothing(res.fb)
        @test iszero(res.w[[2, 3]])
        @test sum(res.w) ≈ 1
    end
    resd = quiet(() -> optimise(MeanRisk(;
                                         opt = JuMPOptimiser(;
                                                             pe = FactorPrior(; pe = nfp,
                                                                              re = DimensionReductionRegression()),
                                                             slv = slv),
                                         fb = EqualWeighted()), rdl))
    @test resd.w ≈ fill(inv(N), N)
    @test isa(resd.fb[1][2].retcode, OptimisationFailure)
    # Over the assets that load on the ready factors alone, every asset is determined, and
    # the prior is the one over the factor prior that states every moment.
    rda = ReturnsResult(; nx = nx[d], X = Xl[:, d], nf = nf, F = F)
    pa = quiet(() -> prior(fp, rda))
    pfa = quiet(() -> prior(FactorPrior(), rda))
    @test pa.mu ≈ pfa.mu atol = 1e-15
    @test pa.sigma ≈ pfa.sigma atol = 1e-15
    # A gap in the returns of d takes it out of the Coverage Universe, and the determined
    # assets of the rest keep the moments of the window with no gap.
    Xg = copy(Xl)
    Xg[5, 4] = NaN
    pg = quiet(() -> prior(fp, ReturnsResult(; nx = nx, X = Xg, nf = nf, F = F)))
    @test findall(isnan, pg.mu) == [2, 3, 4]
    pgr = quiet(() -> prior(FactorPrior(),
                            ReturnsResult(; nx = nx[[1, 5]], X = Xl[:, [1, 5]], nf = nf,
                                          F = F)))
    @test pg.mu[[1, 5]] ≈ pgr.mu atol = 1e-15
    @test pg.sigma[[1, 5], [1, 5]] ≈ pgr.sigma atol = 1e-15
    # A view set whose every row reads f2, or names no factor, leaves no view, so the
    # factor Black-Litterman prior is the factor prior.
    pfp = quiet(() -> prior(fp, rdl))
    for v in ("f2 == 0.001", "f9 == 0.001")
        pv = quiet(() -> prior(FactorBlackLittermanPrior(; pe = nfp,
                                                         views = LinearConstraintEstimator(;
                                                                                           val = v),
                                                         sets = sw), rdl))
        @test isequal(pv.mu, pfp.mu)
        @test isequal(pv.sigma, pfp.sigma)
    end
    # A dense regression determines no asset in the factor and the augmented Black-Litterman
    # priors too.
    for pe in (FactorBlackLittermanPrior(; pe = nfp, re = DimensionReductionRegression(),
                                         views = fv, sets = sw),
               AugmentedBlackLittermanPrior(; f_pe = nfp, re = DimensionReductionRegression(),
                                            a_views = av, f_views = fv, sets = sw))
        @test PO.prices_no_asset(quiet(() -> prior(pe, rdl)))
    end
    # The fit from a state over the same rows gives the batch answer.
    @testset "Online $(nameof(typeof(pe)))" for pe in (fp, first(pairs[3]), abl)
        pr = quiet(() -> prior(pe, rdl))
        pro = quiet(() -> prior(PO.partial_fit!(PO.update_online_estimator(PO.Online(pe)),
                                                rdl)))
        @test isequal(isnan.(pro.mu), isnan.(pr.mu))
        @test pro.mu[d] ≈ pr.mu[d]
        @test pro.sigma[d, d] ≈ pr.sigma[d, d]
    end
end
@testset "A moment estimator that needs more observations than the window holds gives the `NaN` estimate, so a solve falls back (#2604)" begin
    PO = PortfolioOptimisers
    # Each estimator raises a named error over a window shorter than its limit. The prior reads
    # the limit before its fit and gives the `NaN` estimate with a warning that names the
    # cause, so `optimise` falls back. The previous release raised the error from `optimise`.
    rd4 = ReturnsResult(; nx = nx, X = X[1:4, :])
    rd1 = ReturnsResult(; nx = nx, X = X[1:1, :])
    ivc = ImpliedVolatility(; predictor = ImpliedVolatilityRegression(; window = 5),
                            ppy = 252)
    rdi = ReturnsResult(; nx = nx, X = X[1:20, :], iv = abs.(X[1:20, :]) .+ 0.2)
    bop = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya())
    # A limit that reads the shape of the window and the configuration alone (#2612): the
    # small-sample factors of the default MCD have no positive value for 8 rows of 5 assets
    # (the reweighted one) and 6 rows (the raw one), a fixed Tyler intensity of 0.1 needs more
    # than 4 rows of 5 assets, and the Rocke rho at `arp = 0.45` has no width for 5 assets.
    rd8 = ReturnsResult(; nx = nx, X = X[1:8, :])
    rd6 = ReturnsResult(; nx = nx, X = X[1:6, :])
    tpen = TylerCovariance(;
                           shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                intensity = 0.1))
    tnone = TylerCovariance(; shr = TylerShrinkage(; intensity = 0.0))
    # A fit with no fixed centre solves the location too, so a fixed intensity meets the
    # higher bound of the joint fit (#2631). Over 4 rows of 5 assets, the bound of a fixed
    # centre is 1 - 4/5 and the bound of the joint fit is 1 - 3/5. An intensity of 0.2 is
    # above the first by one ulp, and 0.3 is between the two.
    tlow = TylerCovariance(;
                           shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                intensity = 0.2))
    tmid = TylerCovariance(;
                           shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                intensity = 0.3))
    srk = SCovariance(; rho = RockeRho(; arp = 0.45))
    srs = SCovariance(; alg = RobustStartS())
    cases = (("MinimumCovarianceDeterminant",
              EmpiricalPrior(; ce = MinimumCovarianceDeterminant()), rd4,
              r"robust scatter of p assets"),
             ("shrunk MinimumCovarianceDeterminant",
              EmpiricalPrior(;
                             ce = MinimumCovarianceDeterminant(;
                                                               shr = MinimumCovarianceDeterminantShrinkage())),
              rd1, r"shrunk MCD needs"),
             ("TylerCovariance", EmpiricalPrior(; ce = TylerCovariance()), rd4,
              r"observations of positive weight"),
             ("shrunk TylerCovariance",
              EmpiricalPrior(; ce = TylerCovariance(; shr = TylerShrinkage())), rd1,
              r"shrunk Tyler shape"),
             ("SCovariance", EmpiricalPrior(; ce = SCovariance()), rd4, r"start subset"),
             ("MMCovariance", EmpiricalPrior(; ce = MMCovariance()), rd4, r"start subset"),
             ("RobustExpectedReturns", EmpiricalPrior(; me = RobustExpectedReturns()), rd4,
              r"robust scatter of p assets"),
             ("PortfolioOptimisersCovariance",
              EmpiricalPrior(;
                             ce = PortfolioOptimisersCovariance(;
                                                                ce = MinimumCovarianceDeterminant())),
              rd4, r"robust scatter of p assets"),
             ("BodnarOkhrinParolya", EmpiricalPrior(; me = bop), rd4,
              r"Bodnar-Okhrin-Parolya coefficients"),
             ("RankOneCovariance", EmpiricalPrior(; ce = RankOneCovariance()), rd1,
              r"rank-one covariance needs"),
             ("DistanceCovariance", EmpiricalPrior(; ce = DistanceCovariance()), rd1,
              r"length\(v1\)"),
             ("ImpliedVolatility", EmpiricalPrior(; ce = ivc), rdi,
              r"ImpliedVolatilityRegression.window"),
             ("a horizon", EmpiricalPrior(; ce = TylerCovariance(), horizon = 5), rd4,
              r"observations of positive weight"),
             ("the reweighted MCD factor",
              EmpiricalPrior(; ce = MinimumCovarianceDeterminant()), rd8,
              r"small-sample correction of the MCD has no positive factor for 8 observations of 5 assets"),
             ("the raw MCD factor",
              EmpiricalPrior(; ce = MinimumCovarianceDeterminant(; rw = nothing)), rd6,
              r"small-sample correction of the MCD has no positive factor for 6 observations"),
             ("the MCD factor of RobustExpectedReturns",
              EmpiricalPrior(; me = RobustExpectedReturns()), rd8,
              r"small-sample correction of the MCD"),
             ("a fixed penalised Tyler intensity", EmpiricalPrior(; ce = tpen), rd4,
              r"`PenalisedShrinkage` needs an intensity above"),
             ("a Tyler intensity of zero", EmpiricalPrior(; ce = tnone), rd4,
              r"Tyler shape does not exist"),
             ("a penalised Tyler intensity one ulp above the bound of a fixed centre",
              EmpiricalPrior(; ce = tlow), rd4,
              r"`PenalisedShrinkage` needs an intensity above 0\.4"),
             ("a penalised Tyler intensity below the bound of the joint fit",
              EmpiricalPrior(; ce = tmid), rd4,
              r"`PenalisedShrinkage` needs an intensity above 0\.4"),
             ("the Rocke rho", EmpiricalPrior(; ce = srk), rd, r"width of the Rocke rho"),
             ("the Rocke rho of an MMCovariance",
              EmpiricalPrior(; ce = MMCovariance(; s = srk)), rd,
              r"width of the Rocke rho"),
             # The start estimator of `RobustStartS` fits the window, so its limit is a limit
             # of the S estimate (#2627).
             ("the start estimator of an SCovariance", EmpiricalPrior(; ce = srs), rd8,
              r"small-sample correction of the MCD has no positive factor for 8 observations"),
             ("the start estimator of an MMCovariance",
              EmpiricalPrior(; ce = MMCovariance(; s = srs)), rd8,
              r"small-sample correction of the MCD"))
    @testset "$(name)" for (name, pe, r, msg) in cases
        pr = @test_logs((:warn,
                         Regex("EmpiricalPrior prices no asset of the window, and returns the `NaN` estimate: .*" *
                               msg.pattern)), match_mode = :any, prior(pe, r))
        @test PO.prices_no_asset(pr)
        @test pr.X == r.X
        @test_throws PO.NoInvestableAssetError PO.investable_mask(pr)
        # The fit from a state over the same rows gives the batch answer (#2503).
        pro = prior(PO.partial_fit!(pe, r))
        @test PO.prices_no_asset(pro)
        @test pro.X == pr.X
        res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                fb = EqualWeighted()), r)
        @test isa(res.retcode, OptimisationSuccess)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        @test res.w ≈ fill(1 / N, N)
    end
    # A direct call of each estimator keeps its named error.
    @test_throws DomainError cov(MinimumCovarianceDeterminant(), rd4.X)
    @test_throws DomainError cov(MinimumCovarianceDeterminant(;
                                                              shr = MinimumCovarianceDeterminantShrinkage()),
                                 rd1.X)
    @test_throws DomainError cov(TylerCovariance(), rd4.X)
    @test_throws DomainError cov(TylerCovariance(; shr = TylerShrinkage()), rd1.X)
    @test_throws DomainError cov(SCovariance(), rd4.X)
    @test_throws DomainError mean(bop, rd4.X)
    @test_throws ArgumentError cov(RankOneCovariance(), rd1.X)
    @test_throws DimensionMismatch cov(DistanceCovariance(), rd1.X)
    @test_throws DimensionMismatch cor(DistanceCovariance(), rd1.X)
    @test_throws DomainError cov(ivc, rdi.X; iv = rdi.iv)
    # The raise and the read state one cause.
    err = try
        cov(TylerCovariance(), rd4.X)
    catch e
        e
    end
    @test err.msg == PO.fit_rows_message(TylerCovariance(), rd4.X)
    # The factors, the fixed intensity and the width raise from the cause that the prior
    # reads (#2612).
    for (ce, Y) in ((MinimumCovarianceDeterminant(), rd8.X),
                    (MinimumCovarianceDeterminant(; rw = nothing), rd6.X), (tpen, rd4.X),
                    (tnone, rd4.X), (srk, X), (srs, rd8.X))
        err = try
            cov(ce, Y)
        catch e
            e
        end
        @test isa(err, DomainError)
        @test err.msg == PO.fit_rows_message(ce, Y)
    end
    # The cause of the joint fit names its bound, 0.4. With a fixed centre the bound is the
    # lower one, so the estimator and a prior over it fit (#2631).
    tfix = TylerCovariance(; me = MedianExpectedReturns(), shr = tmid.shr)
    err = try
        cov(tmid, rd4.X)
    catch e
        e
    end
    @test isa(err, DomainError)
    @test err.msg == PO.fit_rows_message(tmid, rd4.X)
    @test occursin("above 0.4", err.msg)
    @test isnothing(PO.fit_rows_message(tfix, rd4.X))
    @test all(isfinite, cov(tfix, rd4.X))
    prfix = prior(EmpiricalPrior(; ce = tfix), rd4)
    @test !PO.prices_no_asset(prfix)
    @test all(isfinite, prfix.sigma)
    @test_throws DomainError PO.mcd_correction(MinimumCovarianceDeterminantSmallSampleCorrection(),
                                               5, 8, 0.5, :rew)
    @test PO.mcd_correction(MinimumCovarianceDeterminantSmallSampleCorrection(), 5, 8, 0.5,
                            :raw) > 1
    # A window above each limit, or a configuration with no such limit, gives no cause.
    @test isnothing(PO.fit_rows_message(MinimumCovarianceDeterminant(; rw = nothing),
                                        rd8.X))
    @test isnothing(PO.fit_rows_message(MinimumCovarianceDeterminant(;
                                                                     rw = BisquareReweighting()),
                                        rd8.X))
    @test isnothing(PO.fit_rows_message(MinimumCovarianceDeterminant(;
                                                                     shr = MinimumCovarianceDeterminantShrinkage()),
                                        rd8.X))
    @test isnothing(PO.fit_rows_message(TylerCovariance(; shr = TylerShrinkage()), rd4.X))
    @test isnothing(PO.fit_rows_message(tpen, rd6.X))
    @test isnothing(PO.fit_rows_message(SCovariance(), X))
    @test isnothing(PO.fit_rows_message(srk, hcat(X, X, X, X)))
    @test isnothing(PO.fit_rows_message(srs, X))
    @test isnothing(PO.fit_rows_message(SCovariance(;
                                                    alg = RobustStartS(;
                                                                       ce = MinimumCovarianceDeterminant(;
                                                                                                         ssc = nothing))),
                                        rd8.X))
    # A window above each limit fits, and the limit counts the assets of the Coverage
    # Universe: 12 rows cover 5 of 13 assets, so a robust scatter fits the 5.
    @test isnothing(PO.fit_rows_message(EmpiricalPrior(;
                                                       ce = MinimumCovarianceDeterminant()),
                                        X))
    Xg = hcat(X[1:12, :], fill(NaN, 12, 8))
    @test isnothing(PO.fit_rows_message(TylerCovariance(), Xg))
    # The small-sample factor of the MCD reads the 5 covered assets too: 12 rows have no
    # reweighted factor, and 16 rows do (#2612).
    @test occursin("12 observations of 5 assets",
                   PO.fit_rows_message(MinimumCovarianceDeterminant(), Xg))
    @test isnothing(PO.fit_rows_message(MinimumCovarianceDeterminant(),
                                        hcat(X[1:16, :], fill(NaN, 16, 8))))
    pg = prior(EmpiricalPrior(; ce = TylerCovariance()), Xg)
    @test count(isfinite, pg.mu) == N
    @test isnothing(PO.fit_rows_message(TylerCovariance(), fill(NaN, 2, 3)))
    # A value with no limit gives no cause, and a plain estimator answers for its fields.
    @test isnothing(PO.fit_rows_message(1.0, X))
    @test isnothing(PO.fit_rows_message(EmpiricalPrior(), X[1:1, :]))
end
@testset "A graph reader that needs more observations than the window holds fails the solve, so it falls back (#2648)" begin
    PO = PortfolioOptimisers
    # A clustering, a network or another graph reader is outside the prior, so the guard of
    # the prior (#2604) does not read it. The entry of the fit reads its limit, and the solve
    # fails, so the fallback answers. The small-sample factor of the default MCD has no
    # positive value for 8 rows of 5 assets, and a robust scatter of 5 assets needs more than
    # 4 rows. The previous release raised the error of the MCD from `optimise`.
    nr = string.(1:5)
    Xr = randn(StableRNG(1), 8, 5) ./ 100
    rr8 = ReturnsResult(; nx = nr, X = Xr)
    rr4 = ReturnsResult(; nx = nr, X = Xr[1:4, :])
    mcdc = ClustersEstimator(; ce = MinimumCovarianceDeterminant())
    mcdn = SemiDefinitePhylogenyEstimator(;
                                          pl = NetworkEstimator(;
                                                                ce = MinimumCovarianceDeterminant()))
    opts = (("HierarchicalRiskParity, a seriation",
             HierarchicalRiskParity(; ser = HierarchicalSeriation(; cle = mcdc),
                                    fb = EqualWeighted())),
            ("HierarchicalEqualRiskContribution, a clustering",
             HierarchicalEqualRiskContribution(; cle = mcdc, fb = EqualWeighted())),
            ("MeanRisk, a network of a phylogeny",
             MeanRisk(; opt = JuMPOptimiser(; slv = slv, ple = mcdn), fb = EqualWeighted())))
    @testset "$(name), $(size(r.X, 1)) rows" for (name, opt) in opts, r in (rr8, rr4)
        res = optimise(opt, r)
        @test isa(res.retcode, OptimisationSuccess)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        @test occursin("a graph reader of this optimiser cannot fit the rows of the window",
                       res.fb[1][2].retcode.res)
        @test res.w ≈ fill(0.2, 5)
    end
    # The estimator of an uncertainty set fits a prior of its own, whose guard reads the limit,
    # so that solve fails and falls back too.
    ucs = NormalUncertaintySet(; pe = EmpiricalPrior(; ce = MinimumCovarianceDeterminant()))
    res = with_logger(NullLogger()) do
        return optimise(MeanRisk(; r = UncertaintySetVariance(; ucs = ucs),
                                 opt = JuMPOptimiser(; slv = slv), fb = EqualWeighted()),
                        rr4)
    end
    @test isa(res.fb[1][2].retcode, OptimisationFailure)
    @test res.w ≈ fill(0.2, 5)
    # The readers of an Allocation Set read the limit at the entry of the set.
    pr4 = prior(EmpiricalPrior(), rr4)
    set = ProgrammeAllocationSet(; slv = slv, ple = mcdn)
    err = try
        PO.allocation_set_entry_mask(nothing, (set, rr4, pr4))
    catch e
        e
    end
    @test isa(err, PO.NoInvestableAssetError)
    @test occursin("a graph reader of the Allocation Set cannot fit the rows", err.msg)
    # A step of an Online Update holds its book on such rows, as it does when the prior of
    # the set cannot fit them, and the fold trades from the first step whose rows allow the
    # fit. A robust scatter of 5 assets with no small-sample factor needs 6 rows.
    Xo = randn(StableRNG(1), 30, 5) ./ 100
    rro = ReturnsResult(; nx = nr, X = Xo)
    seto = ProgrammeAllocationSet(; slv = slv,
                                  ple = SemiDefinitePhylogenyEstimator(;
                                                                       pl = NetworkEstimator(;
                                                                                             ce = MinimumCovarianceDeterminant(;
                                                                                                                               ssc = nothing))))
    reso = @test_logs((:warn,
                       r"Held Step at 5: a graph reader of the Allocation Set cannot fit the rows of the window"),
                      match_mode = :any,
                      optimise(OnlinePortfolioSelection(; rule = ExponentiatedGradient(),
                                                        set = seto), rro))
    @test isa(reso.retcode, OptimisationSuccess)
    @test all(isfinite, reso.w) && sum(reso.w) ≈ 1
    @test isnothing(PO.allocation_set_entry_mask(nothing,
                                                 (ProgrammeAllocationSet(; slv = slv,
                                                                         ple = SemiDefinitePhylogenyEstimator(;
                                                                                                              pl = NetworkEstimator())),
                                                  rr4, pr4)))
    # The limit reads the assets that the fit keeps. Over 6 rows of 6 assets a robust scatter
    # needs more than 6 rows. With one asset out of the Investable Mask it needs more than 5.
    Y = randn(StableRNG(3), 6, 6) ./ 100
    ry = ReturnsResult(; nx = string.(1:6), X = Y)
    pry = prior(EmpiricalPrior(), ry)
    ser = HierarchicalSeriation(;
                                cle = ClustersEstimator(;
                                                        ce = MinimumCovarianceDeterminant(;
                                                                                          ssc = nothing)))
    @test occursin("p = 6", PO.graph_reader_rows_message(ser, nothing, pry, ry))
    msk = trues(6)
    msk[6] = false
    @test isnothing(PO.graph_reader_rows_message(ser, msk, pry, ry))
    # A reader at `PriorSource()` reads the rows of the prior. A vector of readers reads each.
    serp = HierarchicalSeriation(;
                                 cle = ClustersEstimator(;
                                                         ce = MinimumCovarianceDeterminant(),
                                                         x_src = PriorSource()))
    @test occursin("p = 5", PO.graph_reader_rows_message(serp, nothing, pr4, rr4))
    @test occursin("p = 5",
                   PO.graph_reader_rows_message([nothing, mcdn], nothing, pr4, rr4))
    @test isnothing(PO.graph_reader_rows_message([nothing], nothing, pr4, rr4))
    # The source picks the rows. Over a prior of 6 rows and returns data of 12 rows, a reader
    # at `PriorSource()` reads the 6 rows of the prior, and a reader at `nothing` the 12 rows.
    rz = ReturnsResult(; nx = string.(1:6), X = randn(StableRNG(4), 12, 6) ./ 100)
    serz = HierarchicalSeriation(;
                                 cle = ClustersEstimator(;
                                                         ce = MinimumCovarianceDeterminant(;
                                                                                           ssc = nothing),
                                                         x_src = PriorSource()))
    @test occursin("p = 6", PO.graph_reader_rows_message(serz, nothing, pry, rz))
    @test isnothing(PO.graph_reader_rows_message(ser, nothing, pry, rz))
    # A plain reader, a result and `nothing` give no cause, and a direct call of a graph verb
    # keeps the named error of the estimator.
    @test isnothing(PO.graph_reader_rows_message((HierarchicalSeriation(), nothing),
                                                 nothing, pr4, rr4))
    @test isnothing(PO.graph_reader_rows_message(HierarchicalSeriation(), msk, pry, ry))
    @test_throws DomainError clusterise(mcdc, rr4.X)
end
@testset "A shrunk mean over a covariance that is not finite is `NaN`, so a solve falls back (#2607)" begin
    PO = PortfolioOptimisers
    # The covariance of one row is `NaN` (#2551), and so is the covariance of a window in the
    # warm-up of an exponentially weighted estimator. The James-Stein and the Bayes-Stein
    # intensities read every entry of the covariance, and the eigenvalue and the inverse that
    # they take raised the LAPACK `ArgumentError` from `prior` and from `optimise`. The shrunk
    # mean is now `NaN` at every asset, so the prior prices no asset and a solve falls back.
    rd1 = ReturnsResult(; nx = nx, X = X[1:1, :])
    rdw = ReturnsResult(; nx = nx, X = X[1:10, :])
    wce = RegimeAdjustedExpWeightedCovariance(; centring = PreCentred())
    cases = (("James-Stein over one row", ShrunkExpectedReturns(), rd1),
             ("Bayes-Stein over one row", ShrunkExpectedReturns(; shr = BayesStein()), rd1),
             ("James-Stein in a warm-up", ShrunkExpectedReturns(; ce = wce), rdw),
             ("Bayes-Stein in a warm-up",
              ShrunkExpectedReturns(; ce = wce, shr = BayesStein()), rdw),
             ("Bodnar-Okhrin-Parolya in a warm-up",
              ShrunkExpectedReturns(; ce = wce, shr = BodnarOkhrinParolya()), rdw))
    @testset "$(name)" for (name, me, r) in cases
        mu = mean(me, r.X)
        @test size(mu) == (1, N)
        @test all(isnan, mu)
        @test all(isnan, mean(me, permutedims(r.X); dims = 2))
        pe = EmpiricalPrior(; me = me)
        pr = prior(pe, r)
        @test PO.prices_no_asset(pr)
        @test all(isnan, pr.mu)
        # The fit from a state over the same rows gives the batch answer (#2503).
        pro = prior(PO.partial_fit!(pe, r))
        @test PO.prices_no_asset(pro)
        @test isequal(pro.mu, pr.mu)
        res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                fb = EqualWeighted()), r)
        @test isa(res.retcode, OptimisationSuccess)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        @test res.w ≈ fill(1 / N, N)
    end
    # A finite covariance keeps the shrunk mean finite.
    @test all(isfinite, mean(ShrunkExpectedReturns(), X))
    @test all(isfinite, mean(ShrunkExpectedReturns(; shr = BayesStein()), X))
end
@testset "The deterministic S start fits two observations of one asset, so a prior over them prices the asset (#2618)" begin
    PO = PortfolioOptimisers
    # The fifth start of `DetS` is the covariance of the ceil(n/2) observations nearest to the
    # centre. Over two observations that is one row, whose covariance is `NaN`, and the
    # eigenvalues of the start raised the LAPACK `ArgumentError` from `cov`, from `prior` and
    # from `optimise`. The start now reads both rows, so the deterministic search agrees with
    # the random one, and every start of three or more observations is the one it was.
    Y = X[1:2, 1:1]
    S = cov(SCovariance(; alg = FastS()), Y)
    @test all(isfinite, PO.detmcd_directions(Y)[5])
    @test size(PO.detmcd_directions(X[1:2, 1:3])[5], 1) == 3
    @test cov(SCovariance(), Y) ≈ S
    @test cov(MMCovariance(), Y)[1] > 0
    @test cov(SCovariance(), Y; mean = [0.0])[1] > 0
    @test mean(RobustExpectedReturns(; ce = SCovariance()), Y) ≈ mean(Y; dims = 1)
    # A window of two rows that covers one asset of the panel: the prior prices that asset,
    # the fold agrees with the batch, and the solve holds it.
    r2 = ReturnsResult(; nx = nx, X = hcat(X[1:2, 1:1], fill(NaN, 2, N - 1)))
    @testset "$(nameof(typeof(ce)))" for ce in (SCovariance(), MMCovariance())
        pe = EmpiricalPrior(; ce = ce)
        pr = prior(pe, r2)
        @test !PO.prices_no_asset(pr)
        @test pr.sigma[1, 1] ≈ cov(ce, Y)[1]
        @test count(isfinite, pr.mu) == 1
        pro = prior(PO.partial_fit!(pe, r2))
        @test isequal(pro.sigma, pr.sigma)
        @test isequal(pro.mu, pr.mu)
        res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                fb = EqualWeighted()), r2)
        @test isa(res.retcode, OptimisationSuccess)
        @test res.w ≈ [1.0, 0.0, 0.0, 0.0, 0.0]
    end
end
@testset "A co-moment whose mean estimator needs more observations than the window holds gives the `NaN` estimate, so a solve falls back (#2613)" begin
    PO = PortfolioOptimisers
    # A coskewness or a cokurtosis fits its mean estimator `me` over the window, and a high
    # order prior read no limit of that estimator, so the prior raised its named error from
    # `prior`, from the fold and from `optimise`. A windowed estimator fits its inner
    # estimator over the rows of its window, and the limit read the whole returns. Each prior
    # now reads the limit over the rows that the fit reads, and gives the `NaN` estimate.
    bop = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya())
    rme = RobustExpectedReturns()
    rd4 = ReturnsResult(; nx = nx, X = X[1:4, :], nf = nf, F = F[1:4, :])
    rd8 = ReturnsResult(; nx = nx, X = X[1:8, :], nf = nf, F = F[1:8, :])
    rd10 = ReturnsResult(; nx = nx, X = X[1:10, :], nf = nf, F = F[1:10, :])
    hop(; kwargs...) = HighOrderPriorEstimator(; pe = EmpiricalPrior(), kwargs...)
    cases = (("a cokurtosis over a Bodnar-Okhrin-Parolya mean",
              hop(; kte = Cokurtosis(; me = bop)), rd4, "HighOrderPriorEstimator",
              r"Bodnar-Okhrin-Parolya coefficients"),
             ("a coskewness over a robust mean", hop(; ske = Coskewness(; me = rme)), rd8,
              "HighOrderPriorEstimator", r"small-sample correction of the MCD"),
             ("a coskewness over a robust mean with no small-sample factor",
              hop(;
                  ske = Coskewness(;
                                   me = RobustExpectedReturns(;
                                                              ce = MinimumCovarianceDeterminant(;
                                                                                                ssc = nothing)))),
              rd4, "HighOrderPriorEstimator", r"robust scatter of p assets"),
             ("a windowed cokurtosis",
              hop(; kte = WindowedCokurtosis(; kte = Cokurtosis(; me = bop), window = 4)),
              rd, "HighOrderPriorEstimator", r"Bodnar-Okhrin-Parolya coefficients"),
             ("a windowed coskewness",
              hop(; ske = WindowedCoskewness(; ske = Coskewness(; me = rme), window = 8)),
              rd, "HighOrderPriorEstimator", r"small-sample correction of the MCD"),
             ("a windowed covariance",
              EmpiricalPrior(;
                             ce = WindowedCovariance(; ce = TylerCovariance(), window = 4)),
              rd, "EmpiricalPrior", r"observations of positive weight"),
             ("a windowed mean",
              EmpiricalPrior(; me = WindowedExpectedReturns(; me = bop, window = 4)), rd,
              "EmpiricalPrior", r"Bodnar-Okhrin-Parolya coefficients"),
             ("a factor cokurtosis over a Bodnar-Okhrin-Parolya mean",
              HighOrderFactorPriorEstimator(; kte = Cokurtosis(; me = bop)),
              ReturnsResult(; nx = nx, X = X[1:3, :], nf = nf, F = F[1:3, :]),
              "HighOrderFactorPriorEstimator", r"Bodnar-Okhrin-Parolya coefficients"),
             # 10 rows give the robust mean of the 3 factors and not that of the 5 assets.
             ("a robust mean of the residuals",
              HighOrderFactorPriorEstimator(; ske = Coskewness(; me = rme)), rd10,
              "HighOrderFactorPriorEstimator",
              r"small-sample correction of the MCD has no positive factor for 10 observations of 5 assets"))
    @testset "$(name)" for (name, pe, r, who, msg) in cases
        pr = @test_logs((:warn,
                         Regex("$(who) prices no asset of the window, and returns the `NaN` estimate: .*" *
                               msg.pattern)), match_mode = :any, prior(pe, r))
        @test PO.prices_no_asset(pr)
        @test size(pr.X) == size(r.X)
        res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                fb = EqualWeighted()), r)
        @test isa(res.retcode, OptimisationSuccess)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        @test res.w ≈ fill(1 / N, N)
    end
    # A co-moment over a mean other than the sample mean has no fold, and the fold of a windowed
    # estimator reads the limit over the rows of its window, as the batch fit does (#2503).
    pro = with_logger(NullLogger()) do
        return prior(PO.partial_fit!(cases[6][2], rd))
    end
    @test PO.prices_no_asset(pro)
    @test pro.X == rd.X
    # The mean of the residuals reads the limit only under the residual correction, and a
    # window above each limit gives the co-moments.
    pf = prior(HighOrderFactorPriorEstimator(; ske = Coskewness(; me = rme), rsd = false),
               rd10)
    @test !PO.prices_no_asset(pf)
    @test all(isfinite, pf.sk)
    ph = prior(hop(; kte = Cokurtosis(; me = bop), ske = Coskewness(; me = rme)), rd)
    @test all(isfinite, ph.kt)
    @test all(isfinite, ph.sk)
    # The limit of a windowed estimator reads the rows of its window and the mask over them.
    wtc = WindowedCovariance(; ce = TylerCovariance(), window = 4)
    @test occursin("4", PO.fit_rows_message(wtc, X))
    @test isnothing(PO.fit_rows_message(WindowedCovariance(; ce = TylerCovariance(),
                                                           window = 20), X[1:30, :]))
    @test isnothing(PO.fit_rows_message(WindowedCovariance(; ce = TylerCovariance()), X))
    @test isnothing(PO.fit_rows_message(wtc, X; amsk = trues(size(X)))) ==
          isnothing(PO.fit_rows_message(TylerCovariance(), X[(end - 3):end, :]))
    @test isnothing(PO.high_order_rows_message(nothing, nothing, X[1:2, :], nothing))
    # The limit counts the weights of the window alone, as the fit does, for the weights of the
    # inner estimator and for those of the window (#2770).
    T = size(X, 1)
    w1 = PO.StatsBase.pweights(ones(T))
    cause4 = PO.fit_rows_message(TylerCovariance(; w = PO.StatsBase.pweights(ones(4))),
                                 X[(end - 3):end, :])
    @test !isnothing(cause4)
    for ce in (WindowedCovariance(; ce = TylerCovariance(; w = w1), window = 4),
               WindowedCovariance(; ce = TylerCovariance(), w = w1, window = 4),
               WindowedCovariance(; ce = TylerCovariance(; w = w1), window = collect((T - 3):T)))
        @test PO.fit_rows_message(ce, X) == cause4
        @test_throws DomainError cov(ce, X)
        # A prior reads the limit before its fit, so it gives the `NaN` estimate and no raise.
        prw = with_logger(NullLogger()) do
            return prior(EmpiricalPrior(; ce = ce), rd)
        end
        @test PO.prices_no_asset(prw)
    end
    # A weight of zero in a window that is long enough takes its row out of the count.
    w0 = PO.StatsBase.pweights([t > T - 3 ? 1.0 : 0.0 for t in 1:T])
    wz = WindowedCovariance(; ce = TylerCovariance(), w = w0, window = 20)
    @test !isnothing(PO.fit_rows_message(wz, X))
    @test_throws DomainError cov(wz, X)
    # A window that is long enough states no limit, with weights and without a window.
    @test isnothing(PO.fit_rows_message(WindowedCovariance(; ce = TylerCovariance(; w = w1),
                                                           window = 20), X))
    @test isnothing(PO.fit_rows_message(WindowedCovariance(; ce = TylerCovariance(),
                                                           w = w1), X))
    # A direct call keeps its named error.
    @test_throws DomainError cokurtosis(Cokurtosis(; me = bop), rd4.X)
    @test_throws DomainError cov(wtc, X)
end
@testset "A co-moment whose mean gives no finite value gives the `NaN` estimate, so a solve falls back (#2646)" begin
    PO = PortfolioOptimisers
    # A shrunk mean over a covariance that is not finite is `NaN` at every asset (#2607), so a
    # co-moment over it has no finite entry. The cokurtosis repaired that tensor and the
    # coskewness took its eigenvalues, and both raised a LAPACK `ArgumentError` from `prior`
    # and from `optimise`. The window is not short, so no row limit states it (#2613). A
    # tensor with no finite diagonal now stays `NaN` (#2551), and each high order prior gives
    # the `NaN` estimate of its low order block with no co-moment.
    wce = RegimeAdjustedExpWeightedCovariance(; centring = PreCentred())
    wme = ShrunkExpectedReturns(; ce = wce)
    js = ShrunkExpectedReturns()
    rd1 = ReturnsResult(; nx = nx, X = X[1:1, :], nf = nf, F = F[1:1, :])
    rd10 = ReturnsResult(; nx = nx, X = X[1:10, :], nf = nf, F = F[1:10, :])
    cases = (("a high order prior in the warm-up of the mean of its co-moments",
              HighOrderPriorEstimator(; kte = Cokurtosis(; me = wme),
                                      ske = Coskewness(; me = wme)), rd10,
              "HighOrderPriorEstimator"),
             ("a high order prior over one row",
              HighOrderPriorEstimator(; kte = Cokurtosis(; me = js),
                                      ske = Coskewness(; me = js)), rd1,
              "HighOrderPriorEstimator"),
             ("a coskewness alone",
              HighOrderPriorEstimator(; kte = nothing, ske = Coskewness(; me = wme)), rd10,
              "HighOrderPriorEstimator"),
             ("a high order factor prior in the warm-up of the mean of its co-moments",
              HighOrderFactorPriorEstimator(; kte = Cokurtosis(; me = wme),
                                            ske = Coskewness(; me = wme)), rd10,
              "HighOrderFactorPriorEstimator"),
             ("a factor cokurtosis alone",
              HighOrderFactorPriorEstimator(; kte = Cokurtosis(; me = wme), ske = nothing),
              rd10, "HighOrderFactorPriorEstimator"))
    @testset "$(name)" for (name, pe, r, who) in cases
        pr = @test_logs((:warn,
                         Regex("$(who) prices no asset of the window, and returns the `NaN` estimate: .*no finite co-moment")),
                        match_mode = :any, prior(pe, r))
        @test PO.prices_no_asset(pr)
        @test isnothing(pr.kt)
        @test isnothing(pr.sk)
        @test size(pr.X) == size(r.X)
        res = with_logger(NullLogger()) do
            return optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                     fb = EqualWeighted()), r)
        end
        @test isa(res.retcode, OptimisationSuccess)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        @test res.w ≈ fill(1 / N, N)
    end
    # A direct call gives the tensor with no finite entry, as a covariance of one row is.
    kt = cokurtosis(Cokurtosis(; me = wme), rd10.X)
    @test size(kt) == (N^2, N^2)
    @test all(isnan, kt)
    sk, V = coskewness(Coskewness(; me = wme), rd10.X)
    @test size(sk) == (N, N^2)
    @test all(isnan, sk)
    @test size(V) == (N, N)
    @test all(isnan, V)
    # A finite co-moment keeps the prior, and a mean past the warm-up gives the co-moments.
    pr = prior(HighOrderPriorEstimator(; kte = Cokurtosis(; me = wme),
                                       ske = Coskewness(; me = wme)), rd)
    @test !PO.prices_no_asset(pr)
    @test all(isfinite, pr.kt)
    @test all(isfinite, pr.V)
    @test isnothing(PO.comoment_no_asset_message(nothing, nothing, N))
    @test isnothing(PO.comoment_no_asset_message(pr.sk, pr.kt, N))
    @test !isnothing(PO.comoment_no_asset_message(sk, nothing, N))
    @test !isnothing(PO.comoment_no_asset_message(nothing, kt, N))
end
