using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, StatsBase, Statistics

# The Coverage Universe of a fit, issue #853, under ADR 0117.
#
# A plain moment estimator refuses a non-finite sample. A prior reduces its returns matrix to
# the Coverage Universe, fits every plain estimator on that clean block, and expands every
# block of its result onto the FULL asset universe with a `NaN` frame outside it.
#
# The oracle is the same estimator on the sample with the non-covered columns removed by
# hand, entry for entry. That is what catches a leak of the gap into the other assets, which
# `GerberIQCovariance` had before this seam existed.
#
# The masks below stay hand-built, issue #981. They are unit fixtures of the mask consumers,
# and they probe states the Span Rule never emits: an active mask that is `false` at one
# interior row of a finitely-priced asset, and an estimation mask that is `false` everywhere.

const PO = PortfolioOptimisers

rng = StableRNG(987654321)
T, N = 60, 4
X0 = randn(rng, T, N) ./ 100 .+ 0.0005
F0 = randn(StableRNG(123456789), T, 3) ./ 100
nx = ["a", "b", "c", "d"]

# The four ways an asset leaves the Coverage Universe of one window.
Xlist = copy(X0)                     # a listing: asset 4 lists at observation 31
Xlist[1:30, 4] .= NaN
Xhol = copy(X0)                      # a holiday: asset 2 misses one quote mid-window
Xhol[15, 2] = NaN
Xdel = copy(X0)                      # a delisting: asset 3 stops at observation 50
Xdel[50:end, 3] .= NaN

full_amsk = trues(T, N)
inactive_amsk = trues(T, N)          # an inactive row: asset 1 leaves the universe once
inactive_amsk[20, 1] = false

function make_panel(amsk, emsk = amsk)
    return AssetPanel(; pf = [NumericPanelField(; name = "mcap", vals = ones(T, N))],
                      amsk = amsk, emsk = emsk)
end

pnl_full = make_panel(full_amsk)
pnl_inactive = make_panel(inactive_amsk)

@testset "Coverage Universe: finite and active at every row" begin
    # No panel, and a complete window: the `nothing` sentinel, never a mask of every `true`.
    @test isnothing(PO.coverage_mask(X0, nothing))
    @test isnothing(PO.coverage_mask(X0, pnl_full))
    # A static panel carries no mask, so its rule is finiteness alone.
    st = AssetPanel(; pf = [NumericPanelField(; name = "mcap", vals = ones(N))])
    @test isnothing(PO.coverage_mask(X0, st))
    @test PO.coverage_mask(Xlist, st) == BitVector([1, 1, 1, 0])

    # Each of the four ways out puts exactly its own asset in the frame.
    @test PO.coverage_mask(Xlist, nothing) == BitVector([1, 1, 1, 0])
    @test PO.coverage_mask(Xhol, nothing) == BitVector([1, 0, 1, 1])
    @test PO.coverage_mask(Xdel, nothing) == BitVector([1, 1, 0, 1])
    @test PO.coverage_mask(X0, pnl_inactive) == BitVector([0, 1, 1, 1])

    # One inactive row is enough, and it is enough on its own: the return is finite there.
    @test all(isfinite, X0)

    # The estimation mask is not read. It names the assets that enter a cross-sectional
    # estimate, and a moment is not one.
    emsk = falses(T, N)
    @test isnothing(PO.coverage_mask(X0, make_panel(full_amsk, emsk)))

    # `dims = 2` reads the same window through the transposed orientation.
    @test PO.coverage_mask(transpose(Xlist), nothing; dims = 2) == BitVector([1, 1, 1, 0])

    # No asset in the Coverage Universe has no answer to give.
    Xnone = copy(X0)
    Xnone[1, :] .= NaN
    @test_throws IsEmptyError PO.coverage_mask(Xnone, nothing)
    @test_throws IsEmptyError PO.coverage_mask(X0, make_panel(falses(T, N)))

    # The panel and the returns matrix describe the same assets, and the asset axis is the
    # only axis that must agree.
    @test_throws DimensionMismatch PO.coverage_mask(X0[:, 1:2], pnl_full)

    # A nested prior may drop rows, so the two observation axes can differ. Each scan reads
    # its own rows, and neither pairs a row of one with a row of the other.
    @test isnothing(PO.coverage_mask(X0[2:end, :], pnl_full))
    @test PO.coverage_mask(X0[2:end, :], pnl_inactive) == BitVector([0, 1, 1, 1])
    @test PO.coverage_mask(Xlist[2:end, :], pnl_inactive) == BitVector([0, 1, 1, 0])
end

@testset "The reduction: the complete window allocates nothing" begin
    cmsk, Xc = PO.coverage_reduction(X0, nothing)
    @test isnothing(cmsk)
    @test Xc === X0
    cmsk, Xc = PO.coverage_reduction(Xlist, nothing)
    @test cmsk == BitVector([1, 1, 1, 0])
    @test Xc == Xlist[:, 1:3]
    # The reduction keeps the caller's orientation.
    cmsk, Xc = PO.coverage_reduction(transpose(Xlist), nothing; dims = 2)
    @test Xc == transpose(Xlist)[1:3, :]
end

@testset "The expansion: every shape writes back into a NaN frame" begin
    cmsk = BitVector([1, 1, 1, 0])
    # The `nothing` sentinel returns its argument untouched, at every arity.
    sigma = [1.0 2.0; 2.0 3.0]
    @test PO.expand_moment(sigma, nothing) === sigma
    @test PO.expand_moment(sigma, nothing, 1) === sigma
    @test PO.expand_moment(sigma, nothing, Val(:kt)) === sigma
    @test PO.expand_columns(sigma, nothing) === sigma
    @test PO.expand_rows(sigma, nothing) === sigma
    @test PO.expand_moment([1.0, 2.0], nothing) == [1.0, 2.0]

    # A covariance-like matrix.
    blk = reshape(collect(1.0:9.0), 3, 3)
    frame = PO.expand_moment(blk, cmsk)
    @test size(frame) == (4, 4)
    @test frame[1:3, 1:3] == blk
    @test all(isnan, frame[4, :])
    @test all(isnan, frame[:, 4])

    # A marginal, in both orientations.
    mu = [1.0 2.0 3.0]
    row = PO.expand_moment(mu, cmsk, 1)
    @test size(row) == (1, 4)
    @test row[1, 1:3] == [1.0, 2.0, 3.0]
    @test isnan(row[1, 4])
    col = PO.expand_moment(permutedims(mu), cmsk, 2)
    @test size(col) == (4, 1)
    @test col[1:3, 1] == [1.0, 2.0, 3.0]
    @test isnan(col[4, 1])

    # A marginal that comes back as a vector rather than a row.
    v = PO.expand_moment([1.0, 2.0, 3.0], cmsk, 1)
    @test v[1:3] == [1.0, 2.0, 3.0]
    @test isnan(v[4])

    # One function cuts the sample and each keyword that has an asset axis. A centre keeps its
    # form, and an array of another length goes to the estimator, which refuses it.
    A = reshape(collect(1.0:8.0), 2, 4)
    m = [1.0 2.0 3.0 4.0]
    kw = (; iv = A, emsk = A .> 2, ivpa = [4.0, 3.0, 2.0, 1.0], mean = m,
          groups = [1, 2, 3, 4], strict = true)
    @test PO.coverage_keyword_columns(nothing, A, 1; kw...) === (nothing, A, kw)
    @test PO.coverage_keyword_columns(cmsk, A, 1; kw...) == (cmsk, A[:, 1:3],
                                                             (; iv = A[:, 1:3], emsk = A[:, 1:3] .> 2, ivpa = [4.0, 3.0, 2.0],
                                                              mean = m[:, 1:3], groups = [1, 2, 3], strict = true))
    At = permutedims(A)
    @test PO.coverage_keyword_columns(cmsk, At, 2; iv = At, emsk = At .> 2,
                                      mean = permutedims(m)) == (cmsk, At[1:3, :],
                                                                 (; iv = At[1:3, :], emsk = At[1:3, :] .> 2, mean = permutedims(m)[1:3, :]))
    @test PO.coverage_reduced_mean(vec(m), cmsk) == [1.0, 2.0, 3.0]
    for x in (nothing, 0, [1.0, 2.0], [1.0 2.0])
        @test PO.coverage_reduced_mean(x, cmsk) === x
    end

    # An idiosyncratic covariance expands in either of the two shapes it takes.
    @test isnothing(PO.expand_moment(nothing, cmsk))
    ev = PO.expand_moment([1.0, 2.0, 3.0], cmsk)
    @test ev[1:3] == [1.0, 2.0, 3.0]
    em = PO.expand_moment(blk, cmsk)
    @test em[1:3, 1:3] == blk

    # The pair index of a co-moment tensor, `a` outermost.
    @test PO.coverage_pair_index(cmsk) == [1, 2, 3, 5, 6, 7, 9, 10, 11]
    @test PO.coverage_pair_index(BitVector([0, 1])) == [4]
end

@testset "The implied volatility seam slices its surface too" begin
    keep = [1, 2, 3]
    iv = fill(0.25, T, N)
    ivpav = [1.1, 1.2, 1.3, 1.4]
    ce = ImpliedVolatility(; ppy = 252, predictor = ImpliedVolatilityPremium())
    sigma = Statistics.cov(ce, Xlist, pnl_full; iv = iv, ivpa = 1.2)
    @test all(isnan, sigma[4, :])
    @test sigma[keep, keep] ==
          Statistics.cov(ce, Xlist[:, keep]; iv = iv[:, keep], ivpa = 1.2)
    # A vector premium carries one entry per asset, so it takes the slice the surface takes.
    sigma2 = Statistics.cov(ce, Xlist, pnl_full; iv = iv, ivpa = ivpav)
    @test sigma2[keep, keep] ==
          Statistics.cov(ce, Xlist[:, keep]; iv = iv[:, keep], ivpa = ivpav[keep])
    rho = Statistics.cor(ce, Xlist, pnl_full; iv = iv, ivpa = 1.2)
    @test rho[keep, keep] ==
          Statistics.cor(ce, Xlist[:, keep]; iv = iv[:, keep], ivpa = 1.2)
    # The complete window takes the path it took before the seam existed.
    @test Statistics.cov(ce, X0, nothing; iv = iv, ivpa = 1.2) ==
          Statistics.cov(ce, X0; iv = iv, ivpa = 1.2)
    @test_throws IsNonFiniteError Statistics.cov(ce, Xlist; iv = iv, ivpa = 1.2)
    @test_throws IsNonFiniteError Statistics.cor(ce, Xlist; iv = iv, ivpa = 1.2)
    # A scalar premium applies to every asset, so it survives the reduction untouched.
    @test PO.coverage_reduced_ivpa(1.2, nothing) == 1.2
    @test PO.coverage_reduced_ivpa(1.2, BitVector([1, 1, 1, 0])) == 1.2
    @test isnothing(PO.coverage_reduced_ivpa(nothing, BitVector([1, 1, 1, 0])))
    @test PO.coverage_reduced_ivpa(ivpav, BitVector([1, 1, 1, 0])) == ivpav[keep]
end

# Every exported plain estimator, and the verb it answers. The oracle is the same estimator
# on the sample with the non-covered columns removed by hand.
plain_cov_estimators = Any[Covariance(), GerberCovariance(), SmythBrobyCovariance(),
                           DistanceCovariance(), LowerTailDependenceCovariance(),
                           KendallCovariance(), SpearmanCovariance(),
                           MutualInformationCovariance(), GerberIQCovariance(),
                           PortfolioOptimisersCovariance()]
plain_mean_estimators = Any[SimpleExpectedReturns(), MedianExpectedReturns()]

@testset "The oracle: the block equals the estimator on the complete columns" begin
    keep = [1, 2, 3]
    Xk = Xlist[:, keep]
    for ce in plain_cov_estimators
        sigma = Statistics.cov(ce, Xlist, pnl_full)
        @test size(sigma) == (N, N)
        @test all(isnan, sigma[4, :])
        @test all(isnan, sigma[:, 4])
        @test sigma[keep, keep] == Statistics.cov(ce, Xk)
        rho = Statistics.cor(ce, Xlist, pnl_full)
        @test rho[keep, keep] == Statistics.cor(ce, Xk)
        @test all(isnan, rho[4, :])
    end
    for me in plain_mean_estimators
        mu = Statistics.mean(me, Xlist, pnl_full)
        @test size(mu) == (1, N)
        @test mu[1, keep] == vec(Statistics.mean(me, Xk))
        @test isnan(mu[1, 4])
    end
    # The marginal verbs of a covariance estimator take the same seam.
    v = Statistics.var(Covariance(), Xlist, pnl_full)
    @test v[1, keep] == vec(Statistics.var(Covariance(), Xk))
    @test isnan(v[1, 4])
    s = Statistics.std(Covariance(), Xlist, pnl_full)
    @test s[1, keep] == vec(Statistics.std(Covariance(), Xk))
    @test isnan(s[1, 4])
    # A variance estimator answers `var` and `std` on its own.
    sv = Statistics.var(SimpleVariance(), Xlist, pnl_full)
    @test sv[1, keep] == vec(Statistics.var(SimpleVariance(), Xk))
    @test isnan(sv[1, 4])
end

@testset "The oracle: the co-moment tensors" begin
    keep = [1, 2, 3]
    Xk = Xlist[:, keep]
    sk, V = coskewness(Coskewness(), Xlist, pnl_full)
    skk, Vk = coskewness(Coskewness(), Xk)
    @test size(sk) == (N, N^2)
    @test size(V) == (N, N)
    @test sk[keep, PO.coverage_pair_index(BitVector([1, 1, 1, 0]))] == skk
    @test all(isnan, sk[4, :])
    @test V[keep, keep] == Vk
    @test all(isnan, V[4, :])

    kt = cokurtosis(Cokurtosis(), Xlist, pnl_full)
    ktk = cokurtosis(Cokurtosis(), Xk)
    idx = PO.coverage_pair_index(BitVector([1, 1, 1, 0]))
    @test size(kt) == (N^2, N^2)
    @test kt[idx, idx] == ktk
    @test all(isnan, kt[4, :])

    # A `nothing` estimator answers `nothing` through the panel seam too.
    @test coskewness(nothing, Xlist, pnl_full) == (nothing, nothing)
    @test isnothing(cokurtosis(nothing, Xlist, pnl_full))
end

@testset "A complete window takes the path it took before the seam existed" begin
    for ce in plain_cov_estimators
        @test Statistics.cov(ce, X0, nothing) == Statistics.cov(ce, X0)
        @test Statistics.cov(ce, X0, pnl_full) == Statistics.cov(ce, X0)
    end
    for me in plain_mean_estimators
        @test Statistics.mean(me, X0, nothing) == Statistics.mean(me, X0)
    end
end

@testset "A plain moment estimator refuses a non-finite sample" begin
    for ce in plain_cov_estimators
        @test_throws IsNonFiniteError Statistics.cov(ce, Xlist)
        @test_throws IsNonFiniteError Statistics.cor(ce, Xlist)
    end
    for me in plain_mean_estimators
        @test_throws IsNonFiniteError Statistics.mean(me, Xlist)
    end
    @test_throws IsNonFiniteError Statistics.var(SimpleVariance(), Xlist)
    @test_throws IsNonFiniteError Statistics.std(SimpleVariance(), Xlist)
    @test_throws IsNonFiniteError Statistics.var(SimpleVariance(), Xlist[:, 4])
    @test_throws IsNonFiniteError coskewness(Coskewness(), Xlist)
    @test_throws IsNonFiniteError cokurtosis(Cokurtosis(), Xlist)
    # The message names the two ways out, so the refusal tells the caller what to do.
    msg = try
        Statistics.cov(Covariance(), Xlist)
    catch e
        e.msg
    end
    @test occursin("prior", msg)
    @test occursin("mask-aware", msg)
end

@testset "A mask-aware estimator takes the whole window" begin
    ce = RegimeAdjustedExpWeightedVariance()
    # The override reads the panel's own masks rather than the Coverage Universe, so an asset
    # that is inactive at one row still carries a number.
    v = Statistics.var(ce, X0, pnl_inactive)
    @test length(v) == N
    @test isfinite(v[1])
    # No panel, and a static panel, both take the estimator's unmasked path.
    @test Statistics.var(ce, X0, nothing) == Statistics.var(ce, X0)
    @test PO.panel_moment_masks(nothing) == (nothing, nothing)
    @test PO.panel_moment_masks(pnl_full) == (pnl_full.amsk, pnl_full.emsk)
end

@testset "The block repair leaves the frame alone" begin
    keep = [1, 2, 3]
    sigma = Statistics.cov(Covariance(), Xlist, pnl_full)
    frame = copy(sigma)
    mp = MatrixProcessing()
    PO.matrix_processing_block!(mp, sigma, Xlist)
    @test all(isnan, sigma[4, :])
    @test all(isnan, sigma[:, 4])
    blk = copy(frame[keep, keep])
    matrix_processing!(mp, blk, Xlist[:, keep])
    @test sigma[keep, keep] == blk

    # A complete matrix takes the ordinary repair, in place.
    sigma2 = Statistics.cov(Covariance(), X0)
    sigma3 = copy(sigma2)
    PO.matrix_processing_block!(mp, sigma2, X0)
    matrix_processing!(mp, sigma3, X0)
    @test sigma2 == sigma3

    # An off-diagonal `NaN` inside the block is refused, and is never peeled away.
    bad = copy(frame)
    bad[1, 2] = NaN
    bad[2, 1] = NaN
    @test_throws IsNonFiniteError PO.matrix_processing_block!(mp, bad, Xlist)

    # A matrix with no finite diagonal entry has an empty block and nothing to repair, so the
    # function returns it as it is, as the shape form does (#2551). The plain repair keeps
    # its refusal.
    none = fill(NaN, N, N)
    @test PO.matrix_processing_block!(mp, none, Xlist) === none
    @test all(isnan, none)
    @test_throws ArgumentError matrix_processing!(mp, fill(NaN, N, N), Xlist)
end

@testset "The composite forwards the panel and repairs the block" begin
    keep = [1, 2, 3]
    ce = PortfolioOptimisersCovariance()
    sigma = Statistics.cov(ce, Xlist, pnl_full)
    @test all(isnan, sigma[4, :])
    @test sigma[keep, keep] == Statistics.cov(ce, Xlist[:, keep])
    # The bare `matrix_processing!` keeps its whole-matrix refusal.
    @test_throws ArgumentError matrix_processing!(MatrixProcessing(), fill(NaN, 2, 2),
                                                  X0[:, 1:2])
end

@testset "The three priors carry a full-universe result" begin
    rd = ReturnsResult(; nx = nx, X = Xlist, nf = ["f1", "f2", "f3"], F = F0)
    keep = [1, 2, 3]
    cmsk = BitVector([1, 1, 1, 0])

    pr = prior(EmpiricalPrior(), Xlist, nothing, pnl_full)
    @test length(pr.mu) == N
    @test size(pr.sigma) == (N, N)
    @test PO.investable_mask(pr) == cmsk
    prk = prior(EmpiricalPrior(), Xlist[:, keep])
    @test pr.mu[keep] == prk.mu
    @test pr.sigma[keep, keep] == prk.sigma

    # The horizon variant travels the same seam.
    prh = prior(EmpiricalPrior(; horizon = 5), Xlist, nothing, pnl_full)
    @test PO.investable_mask(prh) == cmsk
    @test prh.mu[keep] == prior(EmpiricalPrior(; horizon = 5), Xlist[:, keep]).mu

    # The high order prior expands its two tensors onto the full width.
    hop = prior(HighOrderPriorEstimator(), Xlist, nothing, pnl_full)
    @test size(hop.kt) == (N^2, N^2)
    @test size(hop.sk) == (N, N^2)
    @test size(hop.V) == (N, N)
    @test PO.investable_mask(hop) == cmsk
    hopk = prior(HighOrderPriorEstimator(), Xlist[:, keep])
    idx = PO.coverage_pair_index(cmsk)
    @test hop.kt[idx, idx] == hopk.kt
    @test hop.sk[keep, idx] == hopk.sk

    # The factor prior expands every block it writes, its regression result included.
    fp = prior(FactorPrior(), Xlist, F0, pnl_full)
    @test length(fp.mu) == N
    @test size(fp.sigma) == (N, N)
    @test size(fp.X, 2) == N
    @test size(fp.chol, 2) == N
    @test size(fp.rr.M, 1) == N
    @test PO.investable_mask(fp) == cmsk
    fpk = prior(FactorPrior(), Xlist[:, keep], F0)
    @test fp.mu[keep] == fpk.mu
    @test fp.sigma[keep, keep] == fpk.sigma
    @test fp.rr.M[keep, :] == fpk.rr.M
    @test all(isnan, fp.rr.M[4, :])
end

@testset "The expanding-window variance series reduces each window" begin
    # `variance_series` refits a plain estimator per observation, so each window meets the
    # refusal on its own. The panel root reduces the window to the assets it covers, and an
    # asset the window does not cover keeps the `NaN` of the frame.
    ve = SimpleVariance(; corrected = false)
    got = PO.variance_series(ve, Xhol, pnl_full)
    # Asset 2 misses observation 15, so every window from 15 on leaves it at `NaN`.
    @test all(isfinite, got[:, [1, 3, 4]])
    @test all(isfinite, view(got, 1:14, 2))
    @test all(isnan, view(got, 15:T, 2))
    # The covered assets read the same as a fit on the hand-reduced window.
    for t in (1, 14, 15, 30, T)
        cmsk = vec(all(isfinite, view(Xhol, 1:t, :); dims = 1))
        want = vec(Statistics.var(ve, Xhol[1:t, cmsk]; dims = 1))
        @test got[t, cmsk] ≈ want
    end
    # `dims = 2` transposes the same series.
    @test isequal(PO.variance_series(ve, permutedims(Xhol), pnl_full; dims = 2),
                  permutedims(got))
    # No panel is the finiteness-only scan, and it names the same series.
    @test isequal(PO.variance_series(ve, Xhol, nothing), got)
    # An inactive row leaves the asset outside every window that reaches it.
    act = PO.variance_series(ve, X0, pnl_inactive)
    @test all(isnan, view(act, 20:T, 1))
    @test all(isfinite, act[:, 2:end])
    # A window that covers no asset leaves the whole row at `NaN`.
    Xnone = copy(X0)
    Xnone[2, :] .= NaN
    none = PO.variance_series(ve, Xnone, nothing)
    @test all(isfinite, view(none, 1, :))
    @test all(isnan, view(none, 2:T, :))
    # The bare method carries no panel, so it meets the refusal like every plain verb.
    @test_throws PO.IsNonFiniteError PO.variance_series(ve, Xhol)
    # A mask-aware estimator overrides the root and takes the whole window.
    ra = RegimeAdjustedExpWeightedVariance(; decay = 0.94, min_obs = 4, regime_min_obs = 2)
    @test isequal(PO.variance_series(ra, Xhol, pnl_full),
                  PO.variance_series(ra, Xhol; emsk = pnl_full.emsk, amsk = pnl_full.amsk))
end

@testset "A NaN frame refuses a type without NaN, issue #1347" begin
    # A moment of a `Rational` sample stays exact, and `Rational` has no `NaN`. The expansion
    # refuses the block with a named error before it writes the frame, and does not widen it.
    Xr = Rational{Int}.(rand(StableRNG(9), -5:5, T, N))
    # A sample with no gap needs no frame, so the moment stays exact.
    @test eltype(Statistics.cov(Covariance(), Xr, nothing)) <: Rational
    Xrg = copy(Xr)
    Xrg[2, 3] = 1 // 0
    for f in (Statistics.cov, Statistics.cor)
        @test_throws ArgumentError f(Covariance(), Xrg, nothing)
        @test_throws ArgumentError f(Covariance(), Xr, pnl_inactive)
    end
    @test_throws ArgumentError Statistics.mean(SimpleExpectedReturns(), Xrg, nothing)
    @test_throws ArgumentError Statistics.var(SimpleVariance(), Xrg, nothing)
    @test_throws ArgumentError prior(EmpiricalPrior(), Xrg, nothing, pnl_full)
    # The series writes its frame before its first row, so it refuses a sample with no gap.
    @test_throws ArgumentError PO.variance_series(SimpleVariance(), Xr, nothing)
    # The message names the type and the way out.
    err = try
        Statistics.cov(Covariance(), Xrg, nothing)
    catch e
        e
    end
    @test occursin("Rational{Int64} cannot hold NaN", err.msg)
    @test occursin("floating-point type", err.msg)
    @test_throws ArgumentError PO.coverage_nan_frame(similar([1 2; 3 4], (2, 2)))
    # A type that holds `NaN` keeps its own type in the frame.
    @test eltype(PO.coverage_nan_frame(similar(Float32[1 2], (2, 2)))) === Float32
    # The float sample of the same data expands as before.
    sig = Statistics.cov(Covariance(), Float64.(Xrg), nothing)
    @test all(isnan, sig[3, :]) && all(isnan, sig[:, 3])
    @test all(isfinite, sig[[1, 2, 4], [1, 2, 4]])
end

@testset "The mask-aware family answers the series and the marginals, issue #896" begin
    # A mask-aware estimator overrides every panel verb it answers, so the panel call and the
    # masked keyword call name the same answer. Where the override is missing the call lands on
    # the reduce-and-expand root, which reduces the window and undoes the estimator.
    #
    # The three holes this closes: `variance_series` on `RegimeAdjustedExpWeightedCovariance`
    # and on `ExpWeightedVariance`, and `var`, `std` and `variance_series` on
    # `ExpWeightedCovariance`.
    rac = RegimeAdjustedExpWeightedCovariance(; decay = 0.94, min_obs = 4,
                                              regime_min_obs = 2)
    ewv = ExpWeightedVariance(; decay = 0.94, min_obs = 4)
    ewc = ExpWeightedCovariance(; decay = 0.94, min_obs = 4)

    # The panel call and the masked keyword call agree, for every verb of every member.
    @test isequal(PO.variance_series(rac, Xhol, pnl_full),
                  PO.variance_series(rac, Xhol; emsk = pnl_full.emsk, amsk = pnl_full.amsk))
    @test isequal(PO.variance_series(ewv, Xhol, pnl_full),
                  PO.variance_series(ewv, Xhol; amsk = pnl_full.amsk))
    @test isequal(PO.variance_series(ewc, Xhol, pnl_full),
                  PO.variance_series(ewc, Xhol; amsk = pnl_full.amsk))
    @test isequal(Statistics.var(ewc, Xhol, pnl_full),
                  Statistics.var(ewc, Xhol; amsk = pnl_full.amsk))
    @test isequal(Statistics.std(ewc, Xhol, pnl_full),
                  Statistics.std(ewc, Xhol; amsk = pnl_full.amsk))

    # The forward pass names the expanding-window definition: row `t` is the fit on the first
    # `t` observations, and no row reads an observation after its own.
    for (ce, series) in
        ((rac, PO.variance_series(rac, X0)), (ewv, PO.variance_series(ewv, X0)),
         (ewc, PO.variance_series(ewc, X0)))
        @test size(series) == (T, N)
        for t in (1, 3, 4, 5, 30, T)
            @test isequal(series[t, :], vec(Statistics.var(ce, view(X0, 1:t, :); dims = 1)))
        end
    end

    # `dims = 2` transposes the same series. A mask-aware estimator reads its mask in the
    # orientation of `X`, so a transposed call carries a transposed mask, or none.
    for ce in (rac, ewv, ewc)
        @test isequal(PO.variance_series(ce, permutedims(X0); dims = 2),
                      permutedims(PO.variance_series(ce, X0)))
    end
    @test isequal(PO.variance_series(ewv, permutedims(X0); dims = 2,
                                     amsk = permutedims(pnl_full.amsk)),
                  permutedims(PO.variance_series(ewv, X0, pnl_full)))

    # The panel arm turns the mask where the caller turns the sample, so the same panel
    # names the same statistic through the transposed orientation. An arm that handed the
    # panel's mask through unturned met a `T × N` mask with an `N × T` sample and threw a
    # `DimensionMismatch` at `dims = 2` alone, for every verb of every member (issue #1249).
    Xt = permutedims(Xhol)
    for pnl in (pnl_full, pnl_inactive),
        (ce, verbs) in
        ((rac, (Statistics.cov, Statistics.cor, Statistics.var, Statistics.std)),
         (ewv, (Statistics.var, Statistics.std)),
         (ewc, (Statistics.cov, Statistics.cor, Statistics.var, Statistics.std)))

        for verb in verbs
            @test isequal(vec(verb(ce, Xt, pnl; dims = 2)), vec(verb(ce, Xhol, pnl)))
        end
        @test isequal(PO.variance_series(ce, Xt, pnl; dims = 2),
                      permutedims(PO.variance_series(ce, Xhol, pnl)))
    end

    # No panel, and a static panel, both take the estimator's unmasked path.
    @test isequal(PO.variance_series(ewv, X0, nothing), PO.variance_series(ewv, X0))
    @test isequal(Statistics.var(ewc, X0, nothing), Statistics.var(ewc, X0))
    @test isequal(Statistics.std(ewc, X0, nothing), Statistics.std(ewc, X0))

    # The marginal of the covariance member is the diagonal of the covariance of the same call.
    sigma = Statistics.cov(ewc, Xhol, pnl_full)
    @test isequal(vec(Statistics.var(ewc, Xhol, pnl_full)), diag(sigma))
    @test isequal(vec(Statistics.std(ewc, Xhol, pnl_full)), sqrt.(diag(sigma)))

    # The defect the issue names: asset 4 lists at observation 31. The reduce-and-expand root
    # drops it from every window and answers `NaN`; the override answers from the observations
    # it has, once the warm-up is served.
    plain = PO.variance_series(SimpleVariance(; corrected = false), Xlist, pnl_full)
    @test all(isnan, view(plain, :, 4))
    for ce in (rac, ewv, ewc)
        got = PO.variance_series(ce, Xlist, pnl_full)
        @test all(isnan, view(got, 1:30, 4))
        @test all(isfinite, view(got, 35:T, 4))
        # The three assets that never leave the window are untouched by the gap.
        @test all(isfinite, view(got, 5:T, [1, 2, 3]))
    end
    @test all(isfinite, Statistics.var(ewc, Xlist, pnl_full))
    @test all(isfinite, Statistics.std(ewc, Xlist, pnl_full))

    # An inactive row resets the asset, so its count restarts and the warm-up runs again.
    act = PO.variance_series(ewv, X0, pnl_inactive)
    @test isnan(act[20, 1])
    @test all(isfinite, view(act, 5:19, 1))
    @test all(isfinite, view(act, 24:T, 1))

    # `dims` is checked before the pass runs.
    @test_throws DomainError PO.variance_series(ewv, X0; dims = 3)
    @test_throws DomainError PO.variance_series(ewc, X0; dims = 3)
    @test_throws DomainError PO.variance_series(rac, X0; dims = 3)
    # A mask of the wrong size is refused by the pass.
    @test_throws DimensionMismatch PO.variance_series(ewv, X0; amsk = trues(T, N + 1))
end

@testset "A keyword `nothing` states no mask, so the mask of the panel stays" begin
    amsk = trues(T, N)
    amsk[1:25, 1] .= false
    amsk[30:34, 2] .= false
    emsk = copy(amsk)
    emsk[40:50, 3] .= false
    emsk[10:20, 4] .= false
    pnl = make_panel(amsk, emsk)
    cvg = CoveragePolicy()
    regime = RegimeAdjustedExpWeightedCovariance()
    composite(ce) = PortfolioOptimisersCovariance(; ce = ce)
    marginals = (var, std, PO.variance_series)
    matrices = (cov, cor, marginals..., PO.forecast_location)
    price = PriceLevelExpectedReturns()
    # The keywords under which the answer is the one of the panel alone, by family.
    active = ((; amsk = nothing),)
    both = (active..., (; emsk = nothing), (; amsk = nothing, emsk = nothing))
    cases = [(ExpWeightedExpectedReturns(), (mean,), active),
             (SimpleExpectedReturns(; cvg = cvg), (mean,), active),
             (SimpleExpectedReturns(), (mean,), active), (price, (mean,), active),
             (ExpWeightedVariance(), marginals, active),
             (SimpleVariance(; cvg = cvg), marginals, active),
             (RegimeAdjustedExpWeightedVariance(), marginals, both),
             (ExpWeightedCovariance(), matrices, active),
             (Covariance(; cvg = cvg), matrices, active), (Covariance(), matrices, active),
             (regime, matrices, both),
             (composite(Covariance(; cvg = cvg)), matrices, active),
             (composite(regime), matrices, both),
             (Coskewness(; cvg = cvg), (coskewness,), active),
             (Cokurtosis(; cvg = cvg), (cokurtosis,), active)]
    for (est, verbs, kws) in cases, f in verbs, (X, dims) in
                                                ((X0, 1), (permutedims(X0), 2))

        own = f(est, X, pnl; dims = dims)
        # The masks change the answer, so an equal answer shows that the fit read them.
        @test !isequal(own, f(est, X; dims = dims))
        for kw in kws
            @test isequal(f(est, X, pnl; dims = dims, kw...), own)
        end
    end

    # The estimation mask on its own changes the answer of a regime-adjusted estimator.
    @test !isequal(cov(regime, X0, pnl), cov(regime, X0, make_panel(amsk)))
    # A stated mask takes the place of the mask of the panel, and the other one stays.
    other = trues(T, N)
    other[5:15, 3] .= false
    for est in (ExpWeightedCovariance(), Covariance(; cvg = cvg))
        @test isequal(cov(est, X0, pnl; amsk = other), cov(est, X0; amsk = other))
    end
    @test isequal(cov(regime, X0, pnl; amsk = other, emsk = nothing),
                  cov(regime, X0; amsk = other, emsk = emsk))
    @test isequal(cov(regime, X0, pnl; amsk = nothing, emsk = other),
                  cov(regime, X0; amsk = amsk, emsk = other))
    # A prior passes the keyword on to its members.
    pe = EmpiricalPrior(; ce = composite(regime), me = ExpWeightedExpectedReturns())
    pr = prior(pe, X0, nothing, pnl)
    prn = prior(pe, X0, nothing, pnl; amsk = nothing, emsk = nothing)
    @test isequal(prn.mu, pr.mu) && isequal(prn.sigma, pr.sigma)
    # The choice costs the inference of the verb nothing.
    @test @inferred(cov(regime, X0, pnl)) isa Matrix{Float64}
    @test @inferred(cov(ExpWeightedCovariance(), X0, pnl)) isa Matrix{Float64}
end

@testset "The docstrings of 33_CoverageUniverse.jl against numbers" begin
    # `coverage_mask` against its set definition: finite at every row of `X`, and `true` at
    # every row of the active mask, whose row count may differ from the row count of `X`.
    rng = StableRNG(11)
    for _ in 1:200
        Tx, Ta, n = rand(rng, 1:12), rand(rng, 1:12), rand(rng, 1:6)
        X = randn(rng, Tx, n)
        for _ in 1:rand(rng, 0:3)
            X[rand(rng, 1:Tx), rand(rng, 1:n)] = rand(rng, (NaN, Inf, -Inf))
        end
        amsk = rand(rng, Ta, n) .> 0.08
        pnl = AssetPanel(; pf = [NumericPanelField(; name = "m", vals = ones(Ta, n))],
                         amsk = amsk, emsk = amsk)
        want = [all(isfinite, X[:, i]) && all(amsk[:, i]) for i in 1:n]
        for (Xd, dims) in ((X, 1), (permutedims(X), 2))
            if !any(want)
                @test_throws IsEmptyError PO.coverage_mask(Xd, pnl; dims = dims)
            elseif all(want)
                @test isnothing(PO.coverage_mask(Xd, pnl; dims = dims))
            else
                @test PO.coverage_mask(Xd, pnl; dims = dims) == want
            end
        end
    end

    # The four frames of `expand_moment`, entry by entry: position `k(i)` of asset `i` in the
    # Coverage Universe, `NaN` at every other entry.
    for cmsk in (BitVector([1, 0, 1, 1]), BitVector([0, 1, 0, 1, 1]), BitVector([0, 0, 1]))
        C = findall(cmsk)
        n, M = length(C), length(cmsk)
        k = Dict(C[j] => j for j in 1:n)
        m, B = randn(rng, n), randn(rng, n, n)
        S, K = randn(rng, n, n^2), randn(rng, n^2, n^2)
        want_S = fill(NaN, M, M^2)
        want_K = fill(NaN, M^2, M^2)
        for i in C, a in C, b in C
            want_S[i, (a - 1) * M + b] = S[k[i], (k[a] - 1) * n + k[b]]
        end
        for a in C, b in C, c in C, d in C
            want_K[(a - 1) * M + b, (c - 1) * M + d] = K[(k[a] - 1) * n + k[b],
                                                         (k[c] - 1) * n + k[d]]
        end
        mt = PO.expand_moment(m, cmsk, 1)
        @test mt[C] == m
        @test all(isnan, mt[.!cmsk])
        Bt = PO.expand_moment(B, cmsk)
        @test Bt[C, C] == B
        @test count(isnan, Bt) == M^2 - n^2
        St, Vt = PO.expand_moment((S, B), cmsk)
        @test isequal(St, want_S)
        @test isequal(Vt, Bt)
        @test isequal(PO.expand_moment(K, cmsk, Val(:kt)), want_K)
        @test PO.coverage_pair_index(cmsk) == [(a - 1) * M + b for a in C for b in C]
    end
    # The pair index reads the column rule of `kron(o, Y) .* kron(Y, o)`.
    Y = randn(rng, 7, 4)
    o = ones(1, 4)
    KY = kron(o, Y) .* kron(Y, o)
    @test all(KY[:, (a - 1) * 4 + b] == Y[:, b] .* Y[:, a] for a in 1:4, b in 1:4)

    # The implied volatility surface describes the assets of `X`, so its asset axis must match.
    # A narrower surface read two of three columns and answered "every asset covered".
    @test_throws DimensionMismatch PO.coverage_mask(X0, fill(0.2, T, N - 1), nothing)
    @test_throws DimensionMismatch PO.coverage_mask(X0, fill(0.2, T, N + 1), pnl_full)
    @test_throws DimensionMismatch PO.coverage_mask(permutedims(X0), fill(0.2, N - 1, T),
                                                    nothing; dims = 2)
    iv = fill(0.2, T, N)
    iv[3, 2] = NaN
    @test PO.coverage_mask(Xlist, iv, pnl_inactive) == BitVector([0, 0, 1, 0])

    # The series pairs the active mask with `X` row by row, so the two must be the same size.
    # A shorter mask threw a `BoundsError`, and a wider one an unnamed `DimensionMismatch`.
    short = AssetPanel(; pf = [NumericPanelField(; name = "m", vals = ones(T - 5, N))],
                       amsk = trues(T - 5, N), emsk = trues(T - 5, N))
    wide = AssetPanel(; pf = [NumericPanelField(; name = "m", vals = ones(T, N + 1))],
                      amsk = trues(T, N + 1), emsk = trues(T, N + 1))
    ve = SimpleVariance()
    vc = SimpleVariance(; cvg = CoveragePolicy())
    for pnl in (short, wide), est in (ve, vc, GerberCovariance())
        @test_throws DimensionMismatch PO.variance_series(est, Xhol, pnl)
    end
    @test_throws DomainError PO.variance_series(ve, Xhol, pnl_full; dims = 3)
    @test_throws DomainError PO.variance_series(vc, Xhol, pnl_full; dims = 3)

    # The series against its definition, entry by entry.
    got = PO.variance_series(ve, Xlist, pnl_inactive)
    want = fill(NaN, T, N)
    for t in 1:T
        C = [i for i in 1:N if all(isfinite, Xlist[1:t, i]) && all(inactive_amsk[1:t, i])]
        isempty(C) && continue
        want[t, C] = vec(Statistics.var(ve, Xlist[1:t, C]; dims = 1))
    end
    @test isequal(got, want)
    # Every window starts at the first row, so the asset that lists at observation 31 is `NaN`
    # throughout. The available-case seam gives it a number from its second observation on.
    @test all(isnan, view(got, :, 4))
    @test findall(isfinite, view(PO.variance_series(vc, Xlist, pnl_full), :, 4)) == 32:T

    # A Float32 sample stays Float32. Issue #1972 removed the integer case: integer data
    # convert at the carrier.
    @test eltype(PO.variance_series(ve, Float32.(Xhol), pnl_full)) == Float32
    @test eltype(PO.variance_series(vc, Float32.(Xhol), nothing)) == Float32
end
